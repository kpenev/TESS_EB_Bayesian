"""
Find the groups of main-chain walkers that never exchange (TEC-142).

Groups are found by top-down bisection (step 1a), then sets of walkers that
are isolated within them get their own groups (step 1b).
"""

import logging

import numpy
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans

from walker_distances import get_walker_distances
from walker_mixing import find_start_discard

_logger = logging.getLogger(__name__)


def _fit_kmeans(standardized, rng, max_iterations):
    """
    Split points in two by one 2-means run, from a random start.

    The run must converge strictly (an iteration that changes no label), so
    the points are split exactly as ``KMeans.predict()`` with the final
    centers splits any other point (bridge sampling draws).

    Args:
        standardized(array):    The (standardized) points, one per row.

        rng(numpy.random.Generator):    Seeds the run.

        max_iterations(int):    The iteration limit. Reaching it raises an
            error: the run was still converging.

    Returns:
        KMeans:    The fit.
    """

    kmeans = KMeans(
        n_clusters=2,
        init="k-means++",
        n_init=1,
        max_iter=max_iterations,
        tol=0.0,
        random_state=int(rng.integers(2**32)),
    ).fit(standardized)
    if kmeans.n_iter_ >= max_iterations:
        raise RuntimeError(
            f"2-means did not converge within {max_iterations:d} "
            "iterations (--group-kmeans-max-iterations)."
        )
    return kmeans


def _bisect(positions, selected, rng, config):
    """
    Return the ways to split a group of walker positions at a density dip.

    Each 2-means run (in coordinates standardized to the group) gives a trial
    split. The distinct ones with a deep enough density dip between their
    halves are returned.

    Args:
        positions(array):    All walker positions, shape (steps, walkers,
            parameters).

        selected(array):    Which positions are in the group to split,
            shape (steps, walkers).

        rng(numpy.random.Generator):    Seeds the 2-means runs.

        config:    The command line configuration (``group_max_dip``,
            ``group_histogram_bins`` and the ``group_kmeans_*`` options).

    Returns:
        ([dict], float):
            The splits, fewest crossings first (not deepest dip, which is only
            measured along the line between the means, and so may miss a
            shallower part). Entries: ``in_second``: whether each position is
            in the second half, shape (steps, walkers); ``dip``: see
            `_get_dip()`; ``crossing_rate``: the number of walker moves
            between the halves per position in the smaller half (normalizing
            keeps lopsided splits, which see few moves only because they cut
            off a thinly visited edge, from being favored); ``classifier``:
            the fitted ``KMeans`` (``kmeans``) and the ``mean`` and ``scale``
            that standardize positions for it. Also the lowest dip of all runs
            (infinity if every run left a half empty).
    """

    points = positions[selected]
    mean = points.mean(axis=0)
    scale = points.std(axis=0)
    scale[scale == 0] = 1.0
    points = (points - mean) / scale
    splits = {}
    lowest_dip = numpy.inf
    for _ in range(config.group_kmeans_restarts):
        kmeans = _fit_kmeans(points, rng, config.group_kmeans_max_iterations)
        sizes = numpy.bincount(kmeans.labels_, minlength=2)
        if sizes.min() == 0:
            continue
        dip = _get_dip(
            points, kmeans.cluster_centers_, config.group_histogram_bins
        )
        lowest_dip = min(lowest_dip, dip)
        # The same for splits that differ only in which half is the second.
        key = (kmeans.labels_ == kmeans.labels_[0]).tobytes()
        if dip >= config.group_max_dip or key in splits:
            continue
        in_second = numpy.zeros(selected.shape, dtype=bool)
        in_second[selected] = kmeans.labels_ == 1
        splits[key] = {
            "in_second": in_second,
            "dip": dip,
            "crossing_rate": _count_crossings(selected, in_second)
            / sizes.min(),
            "classifier": {"kmeans": kmeans, "mean": mean, "scale": scale},
        }
    return (
        sorted(splits.values(), key=lambda split: split["crossing_rate"]),
        lowest_dip,
    )


def _get_dip(points, centers, num_bins):
    """
    Return how deep the density dips between the two halves of a bisection.

    The points are projected onto the line joining the means of the two
    halves, scaled so the means are at 0 and 1.

    Args:
        points(array):    The points split, one per row.

        centers(array):    The means of the two halves.

        num_bins(int):    The number of histogram bins between -0.5 and 1.5.

    Returns:
        float:    The lowest (3-bin smoothed) histogram count between the
            peaks of the two halves, divided by the lower peak: near 0 for a
            gap, near 1 for none.
    """

    axis = centers[1] - centers[0]
    counts, edges = numpy.histogram(
        (points - centers[0]) @ axis / (axis @ axis),
        bins=num_bins,
        range=(-0.5, 1.5),
    )
    smoothed = numpy.convolve(counts, numpy.ones(3) / 3, mode="same")
    in_first = 0.5 * (edges[1:] + edges[:-1]) < 0.5
    first_peak = numpy.argmax(numpy.where(in_first, smoothed, -1.0))
    second_peak = numpy.argmax(numpy.where(in_first, -1.0, smoothed))
    lowest = smoothed[first_peak : second_peak + 1].min()
    return lowest / min(smoothed[first_peak], smoothed[second_peak])


def _count_crossings(in_group, in_second):
    """Return how many times walkers moved between two halves of a group."""

    return int(
        numpy.sum(
            in_group[:-1] & in_group[1:] & (in_second[:-1] != in_second[1:])
        )
    )


def _find_coarse_groups(positions, config):
    """
    Return the coarse group of every walker position (step 1a of TEC-142).

    Groups are bisected recursively by 2-means. Of the splits where the
    density dips between the two halves (see `_bisect()`), the first between
    whose halves walkers do not mix (see `walker_mixing.py`) is kept. Trying
    the next split if walkers mix matters: otherwise a split they mix across
    could hide one they do not. A group with no such split is not tried
    again, so a group that every 2-means run misses (e.g. the middle one of
    three in a row, if every run cut through it) is missed here;
    `_find_isolated_walkers()` catches it.

    Args:
        positions(array):    The walker positions after the burn-in, shape
            (steps, walkers, parameters).

        config:    The command line configuration (the ``group_*`` options
            and ``seed``).

    Returns:
        (array, [dict]):
            The group of each position, shape (steps, walkers), and a
            record of each split tested for mixing, with the entries of
            `_bisect()` other than ``in_second`` and: ``group``: the group
            split; ``new_group``: the group of its second half; ``walkers``:
            the numbers of walkers ever in each half; ``mixing``: the
            `MixingResult`; ``kept``: whether the group was split. Replaying
            the kept splits in order, each classifying the points currently
            in its group, reproduces the labels.
    """

    rng = numpy.random.default_rng(config.seed)
    labels = numpy.zeros(positions.shape[:2], dtype=int)
    num_groups = 1
    pending = [0]
    tested = []
    while pending:
        group = pending.pop()
        selected = labels == group
        if selected.any(axis=0).sum() < config.group_min_split_walkers:
            continue
        splits, lowest_dip = _bisect(positions, selected, rng, config)
        if not splits:
            _logger.info(
                "Group %d is not split: the lowest density dip is %.2f.",
                group,
                lowest_dip,
            )
        for split in splits:
            in_second = split.pop("in_second")
            mixing = find_start_discard(selected, in_second)
            split.update(
                group=group,
                new_group=num_groups,
                walkers=(
                    int((selected & ~in_second).any(axis=0).sum()),
                    int(in_second.any(axis=0).sum()),
                ),
                mixing=mixing,
                kept=not mixing.mixed,
            )
            tested.append(split)
            if split["kept"]:
                labels[in_second] = num_groups
                pending.extend((group, num_groups))
                num_groups += 1
                break
    return labels, tested


def _find_isolated_sets(walker_positions, coarse_group, rng, config):
    """
    Return the linked sets among the walkers of one coarse group.

    See `_find_isolated_walkers()` for how walkers are linked.

    Args:
        walker_positions([array]):    The positions in the coarse group of
            each of its walkers, one per row.

        coarse_group(int):    The coarse group (for the log).

        rng(numpy.random.Generator):    Chooses the positions used.

        config:    The command line configuration.

    Returns:
        [(array, float)]:
            For each set other than the largest: which of the walkers are in
            it, and their closest approach to the other walkers relative to
            the walkers' spreads (see `get_walker_distances()`).
    """

    distances = get_walker_distances(
        walker_positions, rng, config.walker_max_points
    )
    walker_set = connected_components(
        distances <= config.walker_link_factor, directed=False
    )[1]
    set_sizes = numpy.bincount(walker_set)
    if (set_sizes >= config.group_min_large_walkers).sum() > 1:
        _logger.info(
            "Coarse group %d splits into linked sets of %s walkers, "
            "including several large ones that bisection missed.",
            coarse_group,
            set_sizes.tolist(),
        )
    return [
        (
            walker_set == set_index,
            distances[
                numpy.ix_(walker_set == set_index, walker_set != set_index)
            ].min(),
        )
        for set_index in range(set_sizes.size)
        if set_index != numpy.argmax(set_sizes)
    ]


def _find_isolated_walkers(positions, labels, config):
    """
    Give each set of walkers isolated within its coarse group its own group.

    Step 1b: within each coarse group (`_find_coarse_groups()`), its walkers'
    positions in it are whitened by the group's own covariance, and two
    walkers are linked if their closest approach (see
    `get_walker_distances()`) is at most ``config.walker_link_factor`` times
    the larger of their spreads. Walkers that never exchanged never came
    within each other's range of motion, so each linked set (single linkage)
    other than the group's largest becomes a new group, taking its walkers'
    positions in that coarse group, unless those walkers spend less than
    ``config.walker_min_stay_fraction`` of the window there: such a set is a
    brief excursion of walkers living elsewhere, and is only logged. This
    catches the one or few walkers far from everyone else that bisection
    cannot split off, walkers each stuck in its own hole (even when many of
    them make up a coarse group), and any large group bisection missed (e.g.
    the middle one of three in a row when every 2-means run cut through
    it).

    Args:
        positions(array):    The walker positions, shape (steps, walkers,
            parameters).

        labels(array):    The coarse group of each position, shape (steps,
            walkers).

        config:    The command line configuration (``walker_link_factor``,
            ``walker_max_points``, ``walker_min_stay_fraction``,
            ``group_min_large_walkers`` and ``seed``).

    Returns:
        (array, [dict]):
            The group of each position with the new groups added, and for
            each new group: its index, the coarse group it came from, its
            walkers and their closest approach to the coarse group's other
            walkers relative to the walkers' spreads.
    """

    rng = numpy.random.default_rng(config.seed)
    new_labels = labels.copy()
    num_groups = labels.max() + 1
    isolated = []
    for coarse_group in range(labels.max() + 1):
        in_group = labels == coarse_group
        walkers = numpy.flatnonzero(in_group.any(axis=0))
        if walkers.size < 2:
            continue
        for members, separation in _find_isolated_sets(
            [positions[in_group[:, walker], walker] for walker in walkers],
            coarse_group,
            rng,
            config,
        ):
            members = walkers[members]
            stay = in_group[:, members].mean()
            if stay < config.walker_min_stay_fraction:
                _logger.info(
                    "Walkers %s only passed through an isolated part of "
                    "group %d (%.3f of their positions): an excursion, not "
                    "a group.",
                    members.tolist(),
                    coarse_group,
                    stay,
                )
                continue
            new_labels[:, members] = numpy.where(
                in_group[:, members], num_groups, new_labels[:, members]
            )
            isolated.append(
                {
                    "group": int(num_groups),
                    "coarse_group": coarse_group,
                    "walkers": members.tolist(),
                    "separation": separation,
                }
            )
            num_groups += 1
    return new_labels, isolated


def find_groups(positions, config):
    """
    Return the group of every walker position, logging how it was found.

    Args:
        positions(array):    The walker positions after the burn-in, shape
            (steps, walkers, parameters).

        config:    The command line configuration (the ``group_*`` and
            ``walker_*`` options, ``seed`` and ``thin``).

    Returns:
        (array, array, [dict]):
            The group of each position, shape (steps, walkers), its coarse
            group (before isolated walkers got their own groups), and the
            record of each split tested (see `_find_coarse_groups()`).
    """

    coarse_labels, splits = _find_coarse_groups(positions, config)
    for split in splits:
        _logger.info(
            "Split of group %d (%d | %d walkers ever): dip %.2f, %.2g "
            "crossings per position, thinning %d steps, burn-in %.3g steps "
            "(%.3g in the group per walker), share error %.2g, drift "
            "%.2g +- %.2g: %s.",
            split["group"],
            *split["walkers"],
            split["dip"],
            split["crossing_rate"],
            split["mixing"].fit.thin * config.thin,
            split["mixing"].fit.get_burn_in() * config.thin,
            split["mixing"].mean_steps * config.thin,
            split["mixing"].fit.get_share_error(),
            split["mixing"].drift,
            split["mixing"].drift_error,
            (
                f"not mixed, kept as {split['group']} | {split['new_group']}"
                if split["kept"]
                else "mixed after discarding "
                f"{split['mixing'].discard * config.thin} steps"
            ),
        )
    labels, isolated = _find_isolated_walkers(positions, coarse_labels, config)
    for group in isolated:
        _logger.info(
            "Isolated walkers %s of group %d -> group %d (closest approach "
            "to the group's other walkers %.1f times their spreads).",
            group["walkers"],
            group["coarse_group"],
            group["group"],
            group["separation"],
        )
    return labels, coarse_labels, splits


def is_large(in_group, min_walkers):
    """
    Return whether a group is large: whether the main chain alone samples it.

    The stretch move proposes along lines through pairs of walkers, so a group
    needs at least ndim + 1 walkers present at once to explore all its
    directions. Large groups have a median over steps of walkers present of
    at least ``min_walkers`` (TEC-142; TEC-146 closed): counting walkers ever
    in the group would count those that only pass through.

    Args:
        in_group(array):    Whether each position is in the group, shape
            (steps, walkers).

        min_walkers(int):    The smallest median number of walkers present.

    Returns:
        bool:    Whether the group is large.
    """

    return bool(numpy.median(in_group.sum(axis=1)) >= min_walkers)
