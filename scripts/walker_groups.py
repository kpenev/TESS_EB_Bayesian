"""
Find the groups of main-chain walkers that never exchange (TEC-142).

Groups are found by top-down bisection (step 1a), then sets of walkers that
are isolated within them get their own groups (step 1b).
"""

import logging

import numpy
from scipy.sparse.csgraph import connected_components

from slow_directions import count_correlation_times
from split_boundary import in_second_half
from split_search import find_gaps
from walker_distances import get_walker_distances
from walker_mixing import find_start_discard

_logger = logging.getLogger(__name__)


def _make_split(positions, selected, classifier):
    """
    Return the key and the record of the split a classifier defines.

    Args:
        positions(array):    All walker positions, shape (steps, walkers,
            parameters).

        selected(array):    Which positions are in the group split, shape
            (steps, walkers).

        classifier(dict):    See `_bisect()`.

    Returns:
        (bytes, dict):    The key (the same for splits that differ only in
        which half is the second) and the entries of the split that
        `_bisect()` returns which follow from the classifier.
    """

    second = in_second_half(classifier, positions[selected])
    in_second = numpy.zeros(selected.shape, dtype=bool)
    in_second[selected] = second
    return (second == second[0]).tobytes(), {
        "in_second": in_second,
        "crossing_rate": _count_crossings(selected, in_second)
        / min(second.sum(), second.size - second.sum()),
        "classifier": classifier,
    }


def _order_splits(splits, num_positions):
    """
    Return the splits in the order in which to try them.

    Fewest crossings per position of the smaller half first: across that
    boundary the walkers take longest to equilibrate. The numbers of crossings
    can be small, so a split ties with the first one if it has more crossings
    than that rate gives for its smaller half by at most twice the Poisson
    noise (of the difference). Of those that tie, the one with the deepest dip
    goes first. The next is found in the same way from the remaining ones.

    Args:
        splits([dict]):    The splits (see `_bisect()`).

        num_positions(int):    The number of positions in the group.

    Returns:
        [dict]:    The splits in order.
    """

    remaining = []
    for split in splits:
        in_second = int(split["in_second"].sum())
        smaller = min(in_second, num_positions - in_second)
        remaining.append(
            (split, smaller, round(split["crossing_rate"] * smaller))
        )
    ordered = []
    while remaining:
        _, smaller, crossings = min(
            remaining, key=lambda entry: (entry[2] / entry[1], -entry[1])
        )
        rate = crossings / smaller
        best = min(
            (
                entry
                for entry in remaining
                if entry[2] - rate * entry[1]
                <= 2.0 * numpy.sqrt(entry[2] + rate * entry[1])
            ),
            key=lambda entry: (entry[0]["dip"], -entry[1]),
        )
        ordered.append(best[0])
        remaining = [entry for entry in remaining if entry is not best]
    return ordered


def _bisect(positions, selected, rng, config):
    """
    Return the ways to split a group of walker positions at a gap.

    Args:
        positions(array):    All walker positions, shape (steps, walkers,
            parameters).

        selected(array):    Which positions are in the group to split,
            shape (steps, walkers).

        rng(numpy.random.Generator):    Used by the search for gaps.

        config:    The command line configuration (see
            `split_search.find_gaps()`).

    Returns:
        ([dict], float):
            The splits, in the order in which to try them (see
            `_order_splits()`). Entries: ``in_second``: whether each position
            is in the second half, shape (steps, walkers); ``dip``: the lowest
            density of moves between the halves relative to that typical of
            them, and ``width``: that of the gap (see `split_boundary.Gap`);
            ``source``: the line it was found from; ``crossing_rate``: the
            number of walker moves between the halves per position in the
            smaller half (normalizing keeps lopsided splits, which see few
            moves only because they cut off a thinly visited edge, from being
            favored); ``classifier``: the ends of the ``line`` across which
            the boundary is, the ``mean`` and ``scale`` that standardize
            positions for it, and the boundary's ``offset`` along the line
            (see `split_boundary.in_second_half()`). Also the lowest dip
            found, gap or not (infinity if there is none).
    """

    splits = {}
    lowest_dip = numpy.inf
    for source, gap, classifier in find_gaps(positions, selected, rng, config):
        lowest_dip = min(lowest_dip, gap.dip)
        if gap.width == 0:
            continue
        key, split = _make_split(positions, selected, classifier)
        split.update(dip=gap.dip, width=gap.width, source=source)
        # The first line to give a split defines it.
        splits.setdefault(key, split)
    return _order_splits(splits.values(), selected.sum()), lowest_dip


def _count_crossings(in_group, in_second):
    """Return how many times walkers moved between two halves of a group."""

    return int(
        numpy.sum(
            in_group[:-1] & in_group[1:] & (in_second[:-1] != in_second[1:])
        )
    )


def get_log_volume(points, eigenvalue_floor=1e-12):
    """
    Return the log of the volume a Gaussian with the points' covariance fills.

    That is 1/2 ln det(2 pi C) for C the covariance of the points: such a
    Gaussian's integral over its peak density.

    Args:
        points(array):    The points, one per row.

        eigenvalue_floor(float):    The smallest eigenvalue counted of the
            covariance of the standardized points, so that parameters that do
            not vary do not make the volume zero.

    Returns:
        float:    The log of the volume, in the units of the points.
    """

    scale = points.std(axis=0)
    scale[scale == 0] = 1.0
    eigenvalues = numpy.linalg.eigvalsh(
        numpy.atleast_2d(numpy.cov((points / scale).T))
    )
    return float(
        0.5
        * numpy.log(
            2.0 * numpy.pi * numpy.maximum(eigenvalues, eigenvalue_floor)
        ).sum()
        + numpy.log(scale).sum()
    )


def _get_excursions(selected, in_second, split):
    """
    Return the positions of a split's half visited only on excursions.

    Of a split walkers do not mix across, a half that is usually empty (a
    median of 0 walkers present) while the other is not is visited only on
    brief excursions of walkers of a neighbouring group.
    If both halves are usually empty, occupancy cannot tell which side the
    visitors come from, so neither half is taken as excursions (TEC-161
    comment of 2026-12-14).

    Args:
        selected(array):    Which positions are in the group split, shape
            (steps, walkers).

        in_second(array):    Which of them are in the split's second half.

        split(dict):    The split's record (see `_find_coarse_groups()`),
            with ``mixing`` and ``occupied``.

    Returns:
        array or None:    Which positions are in the half visited only on
        excursions, or None if neither half is.
    """

    if split["mixing"].mixed or min(split["occupied"]) > 0:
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


def _test_split(split, halves, chain, in_group):
    """
    Decide whether to keep a split and add the reasons to its record.

    Args:
        split(dict):    The split's record (see `_bisect()`). Its ``mixing``,
            ``walkers``, ``occupied`` and ``kept`` are set.

        halves((array, array)):    Which positions of the window are in the
            group split, and which of them in its second half, shape (steps,
            walkers).

        chain(array):    See `_find_coarse_groups()`.

        in_group(array):    Which positions of the whole chain are in the
            group split, shape (steps, walkers).

    Returns:
        array:    Which positions of the whole chain are in the second half,
        shape (steps, walkers).
    """

    chain_second = numpy.zeros(in_group.shape, dtype=bool)
    chain_second[in_group] = in_second_half(
        split["classifier"], chain[in_group]
    )
    selected, in_second = halves
    in_first = selected & ~in_second
    split.update(
        mixing=find_start_discard(in_group, chain_second),
        walkers=(
            int(in_first.any(axis=0).sum()),
            int(in_second.any(axis=0).sum()),
        ),
        # A half usually empty is passed through, not a basin: its missing
        # crossings only say its visitors come from elsewhere.
        occupied=(
            float(numpy.median(in_first.sum(axis=1))),
            float(numpy.median(in_second.sum(axis=1))),
        ),
    )
    split["kept"] = not split["mixing"].mixed and min(split["occupied"]) > 0
    return chain_second


def _get_neighbor_covariances(positions, halves, inherited, min_walkers):
    """
    Return the covariance of the large group next to each half of a split.

    Args:
        positions(array):    All walker positions, shape (steps, walkers,
            parameters).

        halves([array]):    Which positions are in each half, shape (steps,
            walkers).

        inherited(array or None):    That of the group split.

        min_walkers(int):    See `is_large()`.

    Returns:
        [array or None]:    For each half the covariance of the other one if
        that is large, otherwise that of the group split: a small group next
        to another says nothing about the widths around it. The group split
        itself would not do, since the half widens it towards itself.
    """

    return [
        (
            numpy.cov(positions[other].T)
            if is_large(other, min_walkers)
            else inherited
        )
        for other in reversed(halves)
    ]


def has_explored(positions, in_group, group, min_times=5):
    """
    Return whether the walkers moved enough to tell a gap from slow walkers.

    Walkers that moved over only a small part of their group leave empty
    space between them, which looks the same as gaps.

    Args:
        positions(array):    The walker positions, shape (steps, walkers,
            parameters).

        in_group(array):    Which of them are in the group, shape (steps,
            walkers).

        group(int):    The group (for the log).

        min_times(float):    How many correlation times they must cover (as
            many as `slow_directions.get_window()` finds the groups from).

    Returns:
        bool:    Whether they do.
    """

    num_times = count_correlation_times(positions, in_group)
    if num_times < min_times:
        _logger.info(
            "The walkers of group %d cover only %.1f correlation times.",
            group,
            num_times,
        )
    return num_times >= min_times


def _search_splits(chain, groups, window, rng, config):
    """
    Test the splits of a group in order, until one is kept.

    A small group is only searched if its walkers moved enough (see
    `has_explored()`); otherwise its local chain has to show the gaps.

    Args:
        chain(array):    See `_find_coarse_groups()`.

        groups((array, int)):    The group of each position of the whole
            chain, shape (steps, walkers), and the group to split.

        window(int):    See `_find_coarse_groups()`.

        rng(numpy.random.Generator):    See `_bisect()`.

        config:    The command line configuration.

    Yields:
        dict:    The record of each split tested (see `_test_split()`), with
        ``in_second`` giving which positions of the whole chain are in its
        second half, shape (steps, walkers).
    """

    in_group = groups[0] == groups[1]
    selected = in_group[-window:]
    if selected.any(axis=0).sum() < 2 or not (
        is_large(selected, config.group_min_large_walkers)
        or has_explored(chain[-window:], selected, groups[1])
    ):
        return
    splits, lowest_dip = _bisect(chain[-window:], selected, rng, config)
    if not splits:
        _logger.info(
            "Group %d is not split: the lowest dip is %.3f.",
            groups[1],
            lowest_dip,
        )
    for split in splits:
        split["in_second"] = _test_split(
            split, (selected, split["in_second"]), chain, in_group
        )
        yield split
        if split["kept"]:
            return


def _find_coarse_groups(chain, window, config):
    """
    Return the coarse group of every walker position (step 1a of TEC-142).

    Groups are bisected recursively by planes at the gaps between their
    walkers, if there are any (see `split_search.py`). Of these splits, in the
    order of `_order_splits()`, the first between whose halves walkers do not
    mix (see `walker_mixing.py`) is kept. The gaps are searched in the last
    ``window`` steps, but the mixing is tested on the whole chain: showing it
    takes about 13 correlation times across the gap, more than the window
    holds. Trying the next split if walkers mix
    matters: otherwise a split they mix across could hide one they do not. A
    group with no such split is not tried again. Walkers that hardly move
    leave no density of moves to find gaps in; `_find_isolated_walkers()`
    separates them.

    Whether the smaller half holds one stuck walker or a real group makes no
    difference: small groups that cannot matter are dropped once the weights
    of the large ones are known (see `negligible_groups.py`).

    A split walkers do not mix across is not kept if either half is
    usually empty (a median number of walkers present over the window of
    zero): such a half is a passage that walkers of a neighbouring group cross
    on brief excursions, entering and leaving from outside the group, so its
    missing crossings say nothing about separation (TEC-142 comment of
    2026-12-03 on occupied halves).

    Args:
        chain(array):    The walker positions after the burn-in, shape
            (steps, walkers, parameters).

        window(int):    How many of the last steps to find the groups from.

        config:    The command line configuration (the ``group_*`` options
            and ``seed``).

    Returns:
        (array, [dict], dict):
            The group of each position in the window, shape (steps, walkers), a
            record of each split tested for mixing, with the entries of
            `_bisect()` other than ``in_second`` and: ``group``: the group
            split; ``new_group``: the group of its second half; ``walkers``:
            the numbers of walkers ever in each half; ``occupied``: the median
            number of walkers present in each half; ``mixing``: the
            `MixingResult`; ``kept``: whether the group was split (never if a
            half is usually empty); ``excursions``: which positions are in a
            half visited only on excursions, or None (see
            `_get_excursions()`); and for a kept split ``log_volume``: that
            of the last large group its halves were cut from, the group split
            if it is large (see `get_volumes_before_cuts()`). Replaying
            the kept splits in order, each classifying the points currently
            in its group, reproduces the labels. Last, by group, the
            covariance of the closest large group up the tree of splits (see
            `_get_neighbor_covariances()`), or None if there is none.
    """

    rng = numpy.random.default_rng(config.seed)
    chain_labels = numpy.zeros(chain.shape[:2], dtype=int)
    num_groups = 1
    # The log volume of the last large group each group was cut from.
    log_volumes = {}
    neighbors = {0: None}
    pending = [0]
    tested = []
    while pending:
        group = pending.pop()
        selected = chain_labels[-window:] == group
        for split in _search_splits(
            chain, (chain_labels, group), window, rng, config
        ):
            chain_second = split.pop("in_second")
            in_second = chain_second[-window:]
            split.update(group=group, new_group=num_groups)
            split["excursions"] = _get_excursions(selected, in_second, split)
            tested.append(split)
            if split["kept"]:
                if not log_volumes or is_large(
                    selected, config.group_min_large_walkers
                ):
                    log_volumes[group] = get_log_volume(
                        chain[-window:][selected]
                    )
                split["log_volume"] = log_volumes[group]
                log_volumes[num_groups] = log_volumes[group]
                neighbors[group], neighbors[num_groups] = (
                    _get_neighbor_covariances(
                        chain[-window:],
                        [selected & ~in_second, in_second],
                        neighbors[group],
                        config.group_min_large_walkers,
                    )
                )
                chain_labels[chain_second] = num_groups
                pending.extend((group, num_groups))
                num_groups += 1
    return chain_labels[-window:], tested, neighbors


def _get_fallback_covariance(positions, labels, group, neighbors, config):
    """
    Return the covariance to use for a group's walkers that hardly move.

    Args:
        positions(array):    The walker positions, shape (steps, walkers,
            parameters).

        labels(array):    The coarse group of each position, shape (steps,
            walkers).

        group(int):    The coarse group.

        neighbors(dict):    See `_find_coarse_groups()`.

        config:    The command line configuration
            (``group_min_large_walkers``).

    Returns:
        array:    The covariance of the group itself if it is large, otherwise
        of the closest large group up the tree of splits, or if there is
        none, of the group with the most positions.
    """

    in_group = labels == group
    if not is_large(in_group, config.group_min_large_walkers):
        if neighbors[group] is not None:
            return neighbors[group]
        in_group = labels == numpy.argmax(numpy.bincount(labels.ravel()))
    return numpy.cov(positions[in_group].T)


def _find_isolated_sets(walker_positions, coarse_group, fallback, rng, config):
    """
    Return the linked sets among the walkers of one coarse group.

    See `_find_isolated_walkers()` for how walkers are linked.

    Args:
        walker_positions([array]):    The positions in the coarse group of
            each of its walkers, one per row.

        coarse_group(int):    The coarse group (for the log).

        fallback(array):    See `_get_fallback_covariance()`.

        rng(numpy.random.Generator):    Chooses the positions used.

        config:    The command line configuration.

    Returns:
        [(array, float)]:
            For each set other than the largest: which of the walkers are in
            it, and their closest approach to the other walkers relative to
            the walkers' spreads (see `get_walker_distances()`).
    """

    distances = get_walker_distances(
        walker_positions,
        rng,
        config.walker_max_points,
        fallback,
        config.bridge_samples_per_parameter * walker_positions[0].shape[1],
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


def _find_isolated_walkers(positions, labels, neighbors, config):
    """
    Give each set of walkers isolated within its coarse group its own group.

    Step 1b: within each coarse group (`_find_coarse_groups()`), two walkers
    are linked if the closest approach of their positions in it (see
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
    one no plane separates from the rest). Groups whose walkers moved too
    little to tell are left whole (see `has_explored()`).

    Args:
        positions(array):    The walker positions, shape (steps, walkers,
            parameters).

        labels(array):    The coarse group of each position, shape (steps,
            walkers).

        neighbors(dict):    See `_find_coarse_groups()`.

        config:    The command line configuration (``walker_link_factor``,
            ``walker_max_points``, ``walker_min_stay_fraction``,
            ``group_min_large_walkers``, ``bridge_samples_per_parameter``: how
            many positions per parameter a covariance needs, and ``seed``).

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
        if walkers.size < 2 or not has_explored(
            positions, in_group, coarse_group
        ):
            continue
        for members, separation in _find_isolated_sets(
            [positions[in_group[:, walker], walker] for walker in walkers],
            coarse_group,
            _get_fallback_covariance(
                positions, labels, coarse_group, neighbors, config
            ),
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


def find_groups(chain, config, window=None):
    """
    Return the group of every walker position, logging how it was found.

    Args:
        chain(array):    The walker positions after the burn-in, shape
            (steps, walkers, parameters).

        config:    The command line configuration (the ``group_*`` and
            ``walker_*`` options, ``seed`` and ``thin``).

        window(int):    How many of the last steps to find the groups from (see
            `_find_coarse_groups()`), all if None.

    Returns:
        (array, array, [dict], dict, array):
            The group of each position in the window, shape (steps,
            walkers), its coarse
            group (before isolated walkers got their own groups), the record
            of each split tested (see `_find_coarse_groups()`), the closest
            approach of each isolated group's walkers to the other
            walkers of their coarse group, relative to the walkers' spreads
            (see `_find_isolated_walkers()`), by group, and which positions
            are excursions: in a 1a half visited only on excursions (see
            `_get_excursions()`) or in a 1b set only passed through. Their
            groups are kept here; `regions.build_region_rule()` drops those
            in small regions (TEC-161).
    """

    if window is None:
        window = len(chain)
    coarse_labels, splits, neighbors = _find_coarse_groups(
        chain, window, config
    )
    for split in splits:
        _logger.info(
            "Split of group %d (%d | %d walkers ever): dip %.2g, %.2g wide, "
            "found from %s, %.2g crossings per position, thinning %d steps, "
            "burn-in %.3g steps (%.3g in the group per walker), share error "
            "%.2g, drift %.2g +- %.2g: %s.",
            split["group"],
            *split["walkers"],
            split["dip"],
            split["width"],
            split["source"],
            split["crossing_rate"],
            split["mixing"].fit.thin * config.thin,
            split["mixing"].fit.get_burn_in() * config.thin,
            split["mixing"].mean_steps * config.thin,
            split["mixing"].fit.get_share_error(),
            split["mixing"].drift,
            split["mixing"].drift_error,
            _describe_outcome(split, config.thin),
        )
    labels, isolated, excursions = _find_isolated_walkers(
        chain[-window:], coarse_labels, neighbors, config
    )
    for split in splits:
        if split["excursions"] is not None:
            excursions |= split["excursions"]
    _log_isolated(isolated)
    before_merge = labels.copy()
    grouping = _merge_emptied_halves(labels, coarse_labels, splits)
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


def _merge_emptied_halves(labels, coarse_labels, splits):
    """
    Undo kept splits that moving isolated walkers out emptied.

    A non-mixing split is kept only if both halves are occupied (a median of
    walkers present above 0). Moving isolated walkers to groups of their own
    can leave a half with almost no positions (e.g. one position of a walker
    passing through): not a basin, and too few positions to define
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

    Returns:
        (array, array, [dict]):    The first three of what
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
            "Split of group %d kept as %d | %d undone: with isolated "
            "walkers moved out, a half has a median of 0 walkers present "
            "(%d | %d positions); group %d takes group %d's "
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
        return labels, coarse_labels, splits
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
    return lookup[labels], lookup[coarse_labels], splits


def get_volumes_before_cuts(positions, grouping, min_walkers):
    """
    Return the log volume of the last large group each group was cut from.

    A group sharing its coarse group with isolated sets of walkers, or being
    one, was cut from the coarse group; any other was cut from the group its
    last kept split divided. If that was itself small, the one it was cut from
    counts, and so on: a few stuck walkers cut from each other say nothing
    about the volume around them.

    Args:
        positions(array):    The walker positions, shape (steps, walkers,
            parameters).

        grouping((array, array, [dict])):    The group and the coarse group
            of each position and the splits tested (see `find_groups()`).

        min_walkers(int):    See `is_large()`.

    Returns:
        dict:    The log volume (see `get_log_volume()`) by group. A group
        never cut is not in it.
    """

    labels, coarse_labels, splits = grouping
    volumes = {}
    for coarse in numpy.unique(coarse_labels):
        in_coarse = coarse_labels == coarse
        groups = numpy.unique(labels[in_coarse])
        bounding = [
            split["log_volume"]
            for split in splits
            if split["kept"] and coarse in (split["group"], split["new_group"])
        ]
        if groups.size > 1 and (
            not bounding or is_large(in_coarse, min_walkers)
        ):
            volume = get_log_volume(positions[in_coarse])
        elif bounding:
            volume = bounding[-1]
        else:
            continue
        volumes.update((int(group), volume) for group in groups)
    return volumes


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
            isolated walkers got their own groups).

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
        dip (see `split_boundary.find_gap()`) and the crossing rate (walker
        moves between the halves per position in the smaller half, see
        `_bisect()`) of each kept split bounding its coarse group (more than
        one if that group was split again). The mixing test's burn-in is not
        given: a split is kept because its walkers do not mix, so it never ends.
        For an isolated set (``"isolated"``), ``closest_approach``: its walkers'
        closest approach to the other walkers of their coarse group, relative to
        their spreads (NaN if the coarse group's largest linked set of walkers
        did not hold most of its positions, so that this region is not the set
        isolated). Nothing for other regions.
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
