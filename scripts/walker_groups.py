"""
Find the groups of main-chain walkers that never exchange (TEC-142).

Groups are found by top-down bisection (step 1a), then sets of walkers that
are isolated within them get their own groups (step 1b).
"""

import logging

import numpy
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans

from split_boundary import in_second_half, place_boundary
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

        max_iterations(int):    The iteration limit.

    Returns:
        KMeans or None:    The fit, or None if the run reached the limit
        while still converging.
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
        return None
    return kmeans


def _measure_trial(points, kmeans, num_bins):
    """
    Return a 2-means run's dip and key, if both its halves exist.

    Args:
        points(array):    The (standardized) points split, one per row.

        kmeans(KMeans):    The run.

        num_bins(int):    See `_get_dip()`.

    Returns:
        dict or None:    ``dip`` (see `_get_dip()`) and ``key`` (the same
        for runs that differ only in which half is the second); None if a
        half is empty.
    """

    if numpy.bincount(kmeans.labels_, minlength=2).min() == 0:
        return None
    return {
        "dip": _get_dip(points, kmeans.cluster_centers_, num_bins),
        "key": (kmeans.labels_ == kmeans.labels_[0]).tobytes(),
    }


def _make_split(positions, selected, classifier, dip):
    """
    Return the key and the record of the split a classifier defines.

    Args:
        positions(array):    All walker positions, shape (steps, walkers,
            parameters).

        selected(array):    Which positions are in the group split, shape
            (steps, walkers).

        classifier(dict):    See `_bisect()`.

        dip(float):    The density dip of the 2-means run the split comes
            from.

    Returns:
        (bytes, dict):    The key (the same for splits that differ only in
        which half is the second) and the split's entries in the list
        `_bisect()` returns.
    """

    second = in_second_half(classifier, positions[selected])
    in_second = numpy.zeros(selected.shape, dtype=bool)
    in_second[selected] = second
    return (second == second[0]).tobytes(), {
        "in_second": in_second,
        "dip": dip,
        "crossing_rate": _count_crossings(selected, in_second)
        / min(second.sum(), second.size - second.sum()),
        "classifier": classifier,
    }


def _bisect(positions, selected, group, rng, config):
    """
    Return the ways to split a group of walker positions at a density dip.

    Each 2-means run (in coordinates standardized to the group) gives a trial
    split. Those with a deep enough density dip between their halves keep
    the run's direction, the line joining its centers, but not its boundary:
    the plane across that line is moved to where walkers cross it least (see
    `split_boundary.place_boundary()`, TEC-164). The distinct splits that
    result are returned. A run that does not converge is dropped (TEC-142
    comment of 2026-12-03 on the 2-means iteration limit); if none converges,
    an error is raised.

    Args:
        positions(array):    All walker positions, shape (steps, walkers,
            parameters).

        selected(array):    Which positions are in the group to split,
            shape (steps, walkers).

        group(int):    The group's label, for the log.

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
            the fitted ``KMeans`` (``kmeans``), whose centers give the
            direction, the ``mean`` and ``scale`` that standardize positions
            for it, and the boundary's ``offset`` along the line between the
            centers (see `split_boundary.in_second_half()`). Also the lowest
            dip of all runs
            (infinity if every run left a half empty).
    """

    points = positions[selected]
    mean = points.mean(axis=0)
    scale = points.std(axis=0)
    scale[scale == 0] = 1.0
    points = (points - mean) / scale
    splits = {}
    # The distinct 2-means runs placed so far: runs that differ can still
    # give the same split once their boundaries are placed.
    placed = set()
    lowest_dip = numpy.inf
    converged = 0
    for _ in range(config.group_kmeans_restarts):
        kmeans = _fit_kmeans(points, rng, config.group_kmeans_max_iterations)
        if kmeans is None:
            continue
        converged += 1
        trial = _measure_trial(points, kmeans, config.group_histogram_bins)
        if trial is None:
            continue
        lowest_dip = min(lowest_dip, trial["dip"])
        if trial["dip"] >= config.group_max_dip or trial["key"] in placed:
            continue
        placed.add(trial["key"])
        classifier = {
            "kmeans": kmeans,
            "mean": mean,
            "scale": scale,
            "offset": place_boundary(points, selected, kmeans.cluster_centers_),
        }
        # The first run to give a split defines it.
        splits.setdefault(
            *_make_split(positions, selected, classifier, trial["dip"])
        )
    if converged == 0:
        raise RuntimeError(
            f"Group {group}: no 2-means run converged within "
            f"{config.group_kmeans_max_iterations:d} iterations "
            "(--group-kmeans-max-iterations)."
        )
    if converged < config.group_kmeans_restarts:
        _logger.warning(
            "Group %d: %d of %d 2-means runs did not converge within %d "
            "iterations and were dropped.",
            group,
            config.group_kmeans_restarts - converged,
            config.group_kmeans_restarts,
            config.group_kmeans_max_iterations,
        )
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


def _get_half_log_det(points, scale, eigenvalue_floor=1e-6):
    """
    Return half the log determinant of the covariance of scaled points.

    Eigenvalues are floored, as in `walker_distances.whiten()`, so constant
    parameters do not make it infinite.
    """

    eigenvalues = numpy.linalg.eigvalsh(
        numpy.atleast_2d(numpy.cov((points / scale).T))
    )
    return 0.5 * float(
        numpy.log(numpy.maximum(eigenvalues, eigenvalue_floor)).sum()
    )


def _find_stuck_residents(
    positions, selected, in_second, log_prob, max_log_mass
):
    """
    Return the stuck permanent residents of a split's smaller half, if any.

    Permanent residents are walkers in the half (the one with fewer
    positions) at every step of the window. They are stuck if a bound on the
    log of their pocket's mass relative to the rest of the group is at most
    ``max_log_mass``: (their best log-probability) - (the best of the group's
    other walkers) + 1/2 [log det of the covariance of the group's positions
    - that of the other walkers' positions], in the group's standardized
    coordinates. It credits the pocket with the group's volume and compares
    it with the rest's own; the volume term keeps a wide side with a lower
    peak but comparable mass from being dropped (TEC-142 comments of
    2026-12-02 and 2026-12-03 on stuck residents).

    Args:
        positions(array):    All walker positions, shape (steps, walkers,
            parameters).

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

        in_second(array):    Which positions are in the split's second half
            (same shape).

        log_prob(array):    The log-probability of each position (same
            shape).

        max_log_mass(float):    The largest log mass bound of stuck walkers.

    Returns:
        (array, float) or None:    The stuck walkers and their log mass
        bound, or None if the half has no permanent residents, nobody else is
        in the group, or the bound is above ``max_log_mass``.
    """

    in_first = selected & ~in_second
    smaller = in_second if in_second.sum() < in_first.sum() else in_first
    residents = numpy.flatnonzero(smaller.all(axis=0))
    others = selected.copy()
    others[:, residents] = False
    if residents.size == 0 or not others.any():
        return None
    scale = positions[selected].std(axis=0)
    scale[scale == 0] = 1.0
    log_mass = float(
        log_prob[:, residents].max()
        - log_prob[others].max()
        + _get_half_log_det(positions[selected], scale)
        - _get_half_log_det(positions[others], scale)
    )
    if log_mass > max_log_mass:
        return None
    return residents, log_mass


def _test_split(positions, selected, in_second, log_prob, max_log_mass):
    """
    Return whether walkers mix across a split, and its stuck walkers if not.

    Args:
        positions(array):    All walker positions, shape (steps, walkers,
            parameters).

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

        in_second(array):    Which of them are in the split's second half.

        log_prob(array):    The log-probability of each position.

        max_log_mass(float):    See `_find_stuck_residents()`.

    Returns:
        (MixingResult, (array, float) or None):    The mixing check (see
        `walker_mixing.find_start_discard()`), and if walkers do not mix, the
        stuck permanent residents of the smaller half with their log mass
        bound (see `_find_stuck_residents()`), or None.
    """

    mixing = find_start_discard(selected, in_second)
    if mixing.mixed:
        return mixing, None
    return mixing, _find_stuck_residents(
        positions, selected, in_second, log_prob, max_log_mass
    )


def _get_excursions(selected, in_second, split):
    """
    Return the positions of a split's half visited only on excursions.

    Of a split walkers do not mix across, with no stuck walkers, a half that
    is usually empty (a median of 0 walkers present) while the other is not
    is visited only on brief excursions of walkers of a neighbouring group.
    If both halves are usually empty, occupancy cannot tell which side the
    visitors come from, so neither half is taken as excursions (TEC-161
    comment of 2026-12-14).

    Args:
        selected(array):    Which positions are in the group split, shape
            (steps, walkers).

        in_second(array):    Which of them are in the split's second half.

        split(dict):    The split's record (see `_find_coarse_groups()`),
            with ``mixing``, ``stuck`` and ``occupied``.

    Returns:
        array or None:    Which positions are in the half visited only on
        excursions, or None if neither half is.
    """

    if split["mixing"].mixed or split["stuck"] is not None:
        return None
    if min(split["occupied"]) > 0:
        return None
    if max(split["occupied"]) == 0:
        _logger.info(
            "Split of group %d: both halves are usually empty (median "
            "walkers present 0 | 0), so neither is recorded as excursions.",
            split["group"],
        )
        return None
    if split["occupied"][1] == 0:
        return in_second
    return selected & ~in_second


def _find_coarse_groups(positions, log_prob, config):
    """
    Return the coarse group of every walker position (step 1a of TEC-142).

    Groups are bisected recursively by planes: each 2-means run gives a
    direction, the plane across it goes where walkers cross least. Of the
    splits where the density dips between the two halves (see `_bisect()`),
    the first between
    whose halves walkers do not mix (see `walker_mixing.py`) is kept. Trying
    the next split if walkers mix matters: otherwise a split they mix across
    could hide one they do not. A group with no such split is not tried
    again, so a group that every 2-means run misses (e.g. the middle one of
    three in a row, if every run cut through it) is missed here;
    `_find_isolated_walkers()` catches it.

    If walkers do not mix across a split, its smaller half's permanent
    residents may be stuck (see `_find_stuck_residents()`). Then the split is
    not kept, the stuck walkers are left out of all further tests of the
    group, and the group is split again from scratch without them: the
    remaining candidate splits were found with them in it (TEC-142 comment of
    2026-12-03 on stuck residents).

    A split walkers do not mix across is also not kept if either half is
    usually empty (a median number of walkers present over the window of
    zero): such a half is a passage that walkers of a neighbouring group cross
    on brief excursions, entering and leaving from outside the group, so its
    missing crossings say nothing about separation (TEC-142 comment of
    2026-12-03 on occupied halves).

    Args:
        positions(array):    The walker positions after the burn-in, shape
            (steps, walkers, parameters).

        log_prob(array):    The log-probability of each position, shape
            (steps, walkers).

        config:    The command line configuration (the ``group_*`` options,
            ``stuck_max_log_mass`` and ``seed``).

    Returns:
        (array, [dict]):
            The group of each position, shape (steps, walkers), and a
            record of each split tested for mixing, with the entries of
            `_bisect()` other than ``in_second`` and: ``group``: the group
            split; ``new_group``: the group of its second half; ``walkers``:
            the numbers of walkers ever in each half; ``occupied``: the median
            number of walkers present in each half; ``stuck``: the stuck
            walkers found at this split and their log mass bound, or None;
            ``mixing``: the `MixingResult`; ``kept``: whether the group was
            split (never if stuck walkers were found or a half is usually
            empty); ``excursions``: which positions are in a half visited
            only on excursions, or None (see `_get_excursions()`). Replaying
            the kept splits
            in order, each classifying the points currently in its group,
            reproduces the labels, except those of walkers found stuck at an
            earlier split (`find_groups()` gives them their own groups).
    """

    rng = numpy.random.default_rng(config.seed)
    labels = numpy.zeros(positions.shape[:2], dtype=int)
    stuck = numpy.zeros(positions.shape[1], dtype=bool)
    num_groups = 1
    pending = [0]
    tested = []
    while pending:
        group = pending.pop()
        selected = (labels == group) & ~stuck
        if selected.any(axis=0).sum() < config.group_min_split_walkers:
            continue
        splits, lowest_dip = _bisect(positions, selected, group, rng, config)
        if not splits:
            _logger.info(
                "Group %d is not split: the lowest density dip is %.2f.",
                group,
                lowest_dip,
            )
        for split in splits:
            in_second = split.pop("in_second")
            split["mixing"], split["stuck"] = _test_split(
                positions,
                selected,
                in_second,
                log_prob,
                config.stuck_max_log_mass,
            )
            split.update(
                group=group,
                new_group=num_groups,
                walkers=(
                    int((selected & ~in_second).any(axis=0).sum()),
                    int(in_second.any(axis=0).sum()),
                ),
                # A half usually empty is passed through, not a basin: its
                # missing crossings only say its visitors come from elsewhere.
                occupied=(
                    float(numpy.median((selected & ~in_second).sum(axis=1))),
                    float(numpy.median(in_second.sum(axis=1))),
                ),
            )
            split["kept"] = (
                not split["mixing"].mixed
                and split["stuck"] is None
                and min(split["occupied"]) > 0
            )
            split["excursions"] = _get_excursions(selected, in_second, split)
            tested.append(split)
            if split["stuck"] is not None:
                # The candidate splits were found with the stuck walkers in
                # the group: split it again from scratch without them.
                stuck[split["stuck"][0]] = True
                pending.append(group)
                break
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
        (array, [dict], array):
            The group of each position with the new groups added; for
            each new group: its index, the coarse group it came from, its
            walkers and their closest approach to the coarse group's other
            walkers relative to the walkers' spreads; and which positions are
            excursions (those of the sets only logged).
    """

    rng = numpy.random.default_rng(config.seed)
    new_labels = labels.copy()
    excursions = numpy.zeros(labels.shape, dtype=bool)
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
                excursions[:, members] |= in_group[:, members]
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
    return new_labels, isolated, excursions


def _describe_outcome(split, thin):
    """Return how the log describes what became of a split tested in 1a."""

    if split["kept"]:
        return f"not mixed, kept as {split['group']} | {split['new_group']}"
    if split["stuck"] is not None:
        return (
            f"not mixed, but walkers {split['stuck'][0].tolist()} are stuck: "
            f"group {split['group']} was split again without them"
        )
    if not split["mixing"].mixed:
        return (
            "not mixed, but a half is usually empty (median walkers present "
            f"{split['occupied'][0]:g} | {split['occupied'][1]:g}): not kept"
        )
    return f"mixed after discarding {split['mixing'].discard * thin} steps"


def _log_isolated(isolated):
    """Log the groups step 1b found (see `_find_isolated_walkers()`)."""

    for group in isolated:
        _logger.info(
            "Isolated walkers %s of group %d -> group %d (closest approach "
            "to the group's other walkers %.1f times their spreads).",
            group["walkers"],
            group["coarse_group"],
            group["group"],
            group["separation"],
        )


def find_groups(positions, log_prob, config):
    """
    Return the group of every walker position, logging how it was found.

    Args:
        positions(array):    The walker positions after the burn-in, shape
            (steps, walkers, parameters).

        log_prob(array):    The log-probability of each position, shape
            (steps, walkers).

        config:    The command line configuration (the ``group_*`` and
            ``walker_*`` options, ``stuck_max_log_mass``, ``seed`` and
            ``thin``).

    Returns:
        (array, array, [dict], [int], dict, array):
            The group of each position, shape (steps, walkers), its coarse
            group (before isolated and stuck walkers got their own groups),
            the record of each split tested (see `_find_coarse_groups()`),
            the groups of stuck walkers, which are to be discarded, the
            closest approach of each isolated group's walkers to the other
            walkers of their coarse group, relative to the walkers' spreads
            (see `_find_isolated_walkers()`), by group, and which positions
            are excursions: in a 1a half visited only on excursions (see
            `_get_excursions()`) or in a 1b set only passed through. Their
            groups are kept here; `regions.build_region_rule()` drops those
            in small regions (TEC-161).
    """

    coarse_labels, splits = _find_coarse_groups(positions, log_prob, config)
    for split in splits:
        if split["stuck"] is not None:
            _logger.info(
                "Split of group %d: walkers %s stay in its smaller half for "
                "the whole window, with a log mass bound of %.1f relative to "
                "the rest of the group: stuck.",
                split["group"],
                split["stuck"][0].tolist(),
                split["stuck"][1],
            )
        _logger.info(
            "Split of group %d (%d | %d walkers ever): dip %.2f, boundary "
            "at %.3f of the way between the means, %.2g crossings per "
            "position, thinning %d steps, burn-in %.3g steps (%.3g in the "
            "group per walker), share error %.2g, drift %.2g +- %.2g: %s.",
            split["group"],
            *split["walkers"],
            split["dip"],
            split["classifier"]["offset"],
            split["crossing_rate"],
            split["mixing"].fit.thin * config.thin,
            split["mixing"].fit.get_burn_in() * config.thin,
            split["mixing"].mean_steps * config.thin,
            split["mixing"].fit.get_share_error(),
            split["mixing"].drift,
            split["mixing"].drift_error,
            _describe_outcome(split, config.thin),
        )
    # Stuck walkers are in no coarse group for 1b, which would otherwise
    # isolate them too; they get their own groups below.
    stuck_walkers = [
        split["stuck"][0] for split in splits if split["stuck"] is not None
    ]
    hidden = coarse_labels.copy()
    if stuck_walkers:
        hidden[:, numpy.concatenate(stuck_walkers)] = -1
    labels, isolated, excursions = _find_isolated_walkers(
        positions, hidden, config
    )
    for split in splits:
        if split["excursions"] is not None:
            excursions |= split["excursions"]
    _log_isolated(isolated)
    stuck_groups = []
    for walkers in stuck_walkers:
        stuck_groups.append(int(labels.max()) + 1)
        labels[:, walkers] = stuck_groups[-1]
        _logger.info(
            "Stuck walkers %s -> group %d.", walkers.tolist(), stuck_groups[-1]
        )
    before_merge = labels.copy()
    grouping = _merge_emptied_halves(
        labels, coarse_labels, splits, stuck_groups
    )
    return (
        *grouping,
        _get_separations(isolated, before_merge, grouping[0]),
        excursions,
    )


def _get_separations(isolated, before_merge, labels):
    """
    Return the closest approach of each isolated group, by its final number.

    Undoing emptied splits (`_merge_emptied_halves()`) renumbers the groups,
    so an isolated group's final number is the final label of one of its
    positions.

    Args:
        isolated([dict]):    The isolated groups, as
            `_find_isolated_walkers()` returns them.

        before_merge(array):    The group of each position before the
            renumbering.

        labels(array):    The group of each position after it.

    Returns:
        dict:    The closest approach (``separation``) by group.
    """

    separations = {}
    for group in isolated:
        step, walker = numpy.argwhere(before_merge == group["group"])[0]
        separations[int(labels[step, walker])] = group["separation"]
    return separations


def _merge_emptied_halves(labels, coarse_labels, splits, stuck_groups):
    """
    Undo kept splits that moving isolated and stuck walkers out emptied.

    A non-mixing split is kept only if both halves are occupied (a median of
    walkers present above 0). Moving isolated and stuck walkers to groups of
    their own can leave a half with almost no positions (e.g. one position of
    a walker passing through): not a basin, and too few positions to define
    a region. Going from the latest kept split back, a split of group g into
    g | n with either half emptied is undone: n's positions take g's number
    (so if g was emptied, n replaces it), and the split is no longer kept, so
    the region rule does not replay it. A later split of n is checked first,
    so n is emptied only if nothing split from it holds positions. The groups
    are then renumbered without gaps, in the same order.

    Args:
        labels(array):    The group of each position, shape (steps,
            walkers).

        coarse_labels(array):    The coarse group of each position.

        splits([dict]):    The splits tested (see `_find_coarse_groups()`);
            ``kept``, ``group`` and ``new_group`` are updated.

        stuck_groups([int]):    The groups of stuck walkers.

    Returns:
        (array, array, [dict], [int]):    The first four of what
        `find_groups()` returns.
    """

    merged = False
    for split in reversed(splits):
        if not split["kept"] or all(
            numpy.median((labels == half).sum(axis=1)) > 0
            for half in (split["group"], split["new_group"])
        ):
            continue
        _logger.info(
            "Split of group %d kept as %d | %d undone: with isolated and "
            "stuck walkers moved out, a half has a median of 0 walkers "
            "present (%d | %d positions); group %d takes group %d's "
            "positions.",
            split["group"],
            split["group"],
            split["new_group"],
            int((labels == split["group"]).sum()),
            int((labels == split["new_group"]).sum()),
            split["group"],
            split["new_group"],
        )
        labels[labels == split["new_group"]] = split["group"]
        coarse_labels[coarse_labels == split["new_group"]] = split["group"]
        split["kept"] = False
        merged = True
    if not merged:
        return labels, coarse_labels, splits, stuck_groups
    # The new number of each group number still in use: lookup[old] = new.
    numbers = numpy.union1d(numpy.unique(labels), numpy.unique(coarse_labels))
    lookup = numpy.zeros(numbers.max() + 1, dtype=labels.dtype)
    lookup[numbers] = numpy.arange(numbers.size)
    # Only kept splits are replayed; both their halves hold positions, so
    # their numbers are in use (those of splits not kept may not be).
    for split in splits:
        if split["kept"]:
            for key in ("group", "new_group"):
                split[key] = int(lookup[split[key]])
    return (
        lookup[labels],
        lookup[coarse_labels],
        splits,
        [int(lookup[group]) for group in stuck_groups],
    )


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


def get_found_by(region, labels, coarse_labels):
    """
    Return how the grouping found a region.

    Args:
        region(int):    The region.

        labels(array):    The group of each main-chain position.

        coarse_labels(array):    The coarse group of each position (before
            isolated and stuck walkers got their own groups).

    Returns:
        str:    ``"whole"`` if the target has a single coarse group and this
        is its main region, ``"split"`` if it is the main region of a coarse
        group from a kept split (step 1a), ``"isolated"`` for a set of walkers
        isolated within its coarse group (step 1b), ``"several"`` if its
        positions are in more than one coarse group. The main region of a
        coarse group is the one with most of its positions.
    """

    coarse = numpy.unique(coarse_labels[labels == region])
    if coarse.size > 1:
        return "several"
    in_coarse = coarse_labels == coarse[0]
    groups, counts = numpy.unique(labels[in_coarse], return_counts=True)
    if groups[counts.argmax()] != region:
        return "isolated"
    return "whole" if numpy.unique(coarse_labels).size == 1 else "split"


def get_found_details(region, found_by, grouping):
    """
    Return the measurements behind how the grouping found a region.

    Args:
        region(int):    The region.

        found_by(str):    How it was found (see `get_found_by()`).

        grouping((array, array, [dict], dict)):    The group and the coarse
            group of each main-chain position, the splits tested and the
            closest approach of each isolated group (see `find_groups()`).

    Returns:
        dict:    For the main region of a coarse group from kept splits
        (``"split"``), ``split_dips`` and ``split_crossing_rates``: the
        density dip and the crossing rate (walker moves between the halves
        per position in the smaller half, see `_bisect()`) of each kept split
        bounding its coarse group (more than one if that group was split
        again). The mixing test's burn-in is not given: a split is kept
        because its walkers do not mix, so it never ends. For an isolated
        set (``"isolated"``), ``closest_approach``: its walkers' closest
        approach to the other walkers of their coarse group, relative to
        their spreads (NaN if the coarse group's largest linked set of
        walkers did not hold most of its positions, so that this region is
        not the set isolated). Nothing for other regions.
    """

    labels, coarse_labels, splits, separations = grouping
    if found_by == "isolated":
        return {"closest_approach": float(separations.get(region, numpy.nan))}
    if found_by != "split":
        return {}
    coarse = coarse_labels[labels == region][0]
    bounding = [
        split
        for split in splits
        if split["kept"] and coarse in (split["group"], split["new_group"])
    ]
    return {
        "split_dips": [float(split["dip"]) for split in bounding],
        "split_crossing_rates": [
            float(split["crossing_rate"]) for split in bounding
        ],
    }
