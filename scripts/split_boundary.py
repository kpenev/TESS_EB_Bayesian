"""
Where along a line a group of walker positions has gaps (TEC-164).

A step 1a split's direction is that of a line: one joining the centers of a
2-means run, or one along which walkers move slowly. Its boundary is a plane
across that line, like 2-means's, but not necessarily halfway: 2-means puts it
at the midpoint, which can be in the tail of a large, wide half even when a
clean gap lies nearer the other. Planes go where walkers cross least for the
number of positions beyond them, if that is rare enough, compared to the
centers of both halves, to be a gap (see `find_boundaries()`).
"""

import numpy


def project(points, centers, block_size=100000):
    """
    Return where points are along the line joining two centers.

    Elementwise products and a sum per row (not a matrix product), so a
    point's value does not depend on how many points are projected with it:
    a split's labels and its replay in `in_second_half()` agree exactly.

    Args:
        points(array):    The (standardized) points, one per row.

        centers(array):    The two centers, one per row.

        block_size(int):    How many points to project at a time (several
            times faster than all at once for millions of points).

    Returns:
        array:    The offset of each point along the line, 0 at the first
        center and 1 at the second.
    """

    axis = centers[1] - centers[0]
    offsets = numpy.empty(points.shape[0])
    for start in range(0, offsets.size, block_size):
        block = slice(start, start + block_size)
        offsets[block] = ((points[block] - centers[0]) * axis).sum(axis=1)
    return offsets / (axis @ axis)


def in_second_half(classifier, points):
    """
    Return whether points are in the second half of a split.

    Args:
        classifier(dict):    The split's ``classifier`` (see
            `walker_groups._bisect()`): the two ends of the ``line`` across
            which the boundary is, the ``mean`` and ``scale`` that standardize
            points for it, and the boundary's ``offset`` along the line (see
            `project()`).

        points(array):    The points, one per row.

    Returns:
        array:    Whether each point is beyond the split's boundary.
    """

    return (
        project(
            (points - classifier["mean"]) / classifier["scale"],
            classifier["line"],
        )
        > classifier["offset"]
    )


def _count_crossings(offsets, selected):
    """
    Return the positions in order along the line and the crossings between.

    Args:
        offsets(array):    The offset of each of the group's positions along
            the line (see `project()`), in the order of the true entries of
            ``selected``.

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

    Returns:
        (array, array):    The sorted offsets, and for each but the last the
        number of moves of walkers (from one step to the next, within the
        group) across a plane right after it. Right only for planes between
        different offsets.
    """

    order = numpy.argsort(offsets)
    in_order = numpy.empty(order.size, dtype=int)
    in_order[order] = numpy.arange(order.size)
    ranks = numpy.empty(selected.shape, dtype=int)
    ranks[selected] = in_order
    moved = selected[:-1] & selected[1:]
    ends = ranks[:-1][moved], ranks[1:][moved]
    # A move crosses every plane between its ends: those at or after the lower
    # end and before the upper one.
    changes = numpy.bincount(
        numpy.minimum(*ends), minlength=offsets.size
    ) - numpy.bincount(numpy.maximum(*ends), minlength=offsets.size)
    return offsets[order], numpy.cumsum(changes)[:-1]


def _get_center_rates(crossings, separate, start, size):
    """
    Return the crossing rate at the center of each of a set of halves.

    That is the number of crossings of the plane at the median of the half's
    positions, per position on the side of it with fewer of them, counting
    only the half's own.

    Args:
        crossings(array):    See `_get_crossing_ratios()`.

        separate(array):    See `_get_crossing_ratios()`.

        start(array):    Where each half's positions start in the order along
            the line.

        size(array):    How many positions each half has.

    Returns:
        array:    The rates; 0 if no plane between different offsets has half
        or fewer of the half's positions before it.
    """

    # The last plane between different offsets up to the median.
    center = numpy.maximum.accumulate(
        numpy.where(separate, numpy.arange(separate.size), -1)
    )[numpy.maximum(start + size // 2 - 1, 0)]
    before_center = center + 1 - start
    smaller = numpy.minimum(before_center, size - before_center)
    valid = smaller > 0
    rates = numpy.zeros(start.size)
    rates[valid] = crossings[center[valid]] / smaller[valid]
    return rates


def _get_crossing_ratios(crossings, separate, planes):
    """
    Return how rarely each plane is crossed compared to its halves' centers.

    The crossing rate of a plane is the number of crossings per position in
    the smaller half. A gap is a dip: the rate gets low and then high again on
    the other side. So a plane is compared to the lower of the rates at the
    centers of its two halves (see `_get_center_rates()`). Compared to the
    larger half only, a group whose walkers are slower on one side would seem
    to have a gap (TEC-164). The ratio is about 1 or more for planes within one
    mode, and near 0 for a gap that walkers rarely cross.

    Args:
        crossings(array):    The crossings of the plane after each position in
            order along the line but the last (see `_count_crossings()`).

        separate(array):    Whether each plane is between different offsets.

        planes(array):    The (indices of the) planes to return.

    Returns:
        array:    The ratio of each of ``planes``: 0 if it is never crossed;
        otherwise, infinity if the center of one of its halves never is.
    """

    in_first = planes + 1
    in_second = crossings.size + 1 - in_first
    center_rates = numpy.minimum(
        _get_center_rates(
            crossings, separate, numpy.zeros_like(in_first), in_first
        ),
        _get_center_rates(crossings, separate, in_first, in_second),
    )
    rates = crossings[planes] / numpy.minimum(in_first, in_second)
    ratios = numpy.full(planes.size, numpy.inf)
    numpy.divide(rates, center_rates, out=ratios, where=center_rates > 0)
    ratios[rates == 0] = 0.0
    return ratios


def _find_ties(crossings, smaller, lowest):
    """
    Return which planes are crossed as rarely as a given one.

    The numbers of crossings can be small, so a plane ties with the given one
    if its number of crossings is above what the crossing rate of that one
    gives for its smaller half by at most twice the Poisson noise (of the
    difference).

    Args:
        crossings(array):    The number of crossings of each plane.

        smaller(array):    The number of positions in its smaller half.

        lowest(int):    The index of the given plane.

    Returns:
        array:    Whether each plane ties (always for the given one).
    """

    expected = crossings[lowest] * smaller / smaller[lowest]
    return crossings - expected <= 2.0 * numpy.sqrt(crossings + expected)


def _find_widest_stretch(planes, candidates, starts, ends):
    """
    Return the ends of the widest stretch of the line without other planes.

    Args:
        planes(array):    The planes (indices) that may be in the stretch,
            sorted.

        candidates(array):    All planes considered, sorted.

        starts(array):    The offset of the position before each plane.

        ends(array):    The offset of the position after each plane.

    Returns:
        (float, float):    Where the stretch starts and ends.
    """

    places = numpy.searchsorted(candidates, planes)
    stretches = numpy.split(
        planes, numpy.flatnonzero(numpy.diff(places) > 1) + 1
    )
    return max(
        ((starts[stretch[0]], ends[stretch[-1]]) for stretch in stretches),
        key=lambda stretch: stretch[1] - stretch[0],
    )


def _find_minima(rates, allowed, max_crossing_ratio):
    """
    Return the separate minima of the crossing rate along a line.

    The allowed plane with the lowest rate is one, then the one with the
    lowest rate of those separate from it, and so on. Two planes are separate
    if between them the rate rises enough for both to be dips by the rule for
    gaps: the rate of each is below ``max_crossing_ratio`` times the highest
    rate between them.

    Args:
        rates(array):    The crossing rate of each plane, in order along the
            line.

        allowed(array):    Whether each plane can be (part of) a minimum.

        max_crossing_ratio(float):    See `find_boundaries()`.

    Returns:
        [(int, array)]:    For each minimum, lowest rate first, the index of
        its plane, and which planes belong to it: those allowed and not
        separate from it, nor part of a lower one.
    """

    remaining = allowed.copy()
    minima = []
    while remaining.any():
        planes = numpy.flatnonzero(remaining)
        lowest = planes[rates[planes].argmin()]
        # The highest rate from each plane to the lowest one.
        highest = numpy.concatenate(
            [
                numpy.maximum.accumulate(rates[lowest::-1])[::-1],
                numpy.maximum.accumulate(rates[lowest:])[1:],
            ]
        )
        # The lowest one's own rate is no higher.
        separate = remaining & (rates < max_crossing_ratio * highest)
        separate[lowest] = False
        minima.append((lowest, remaining & ~separate))
        remaining = separate
    return minima


def find_boundaries(points, selected, centers, max_crossing_ratio):
    """
    Return where along a line a group can be split: its separate gaps.

    Of the planes between the two ends of the line, those crossed rarely
    enough for a gap are allowed: their crossing ratio (see
    `_get_crossing_ratios()`) is below ``max_crossing_ratio``. Each separate
    minimum of the crossing rate among them (see `_find_minima()`) gives a
    boundary, not only the lowest: that one may cut off a sliver that is not
    kept, and hide a gap next to a real group (TEC-164). The boundary goes to
    the middle of the widest stretch of the line with only planes of the
    minimum that tie with its lowest rate (see `_find_ties()`): a sliver
    within a group of walkers that barely move may happen to be crossed less
    than a wide gap (TEC-164 comment of 2026-12-17).

    Args:
        points(array):    The group's standardized positions, one per row, in
            the order of the true entries of ``selected``.

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

        centers(array):    The two ends of the line (e.g. a 2-means run's
            centers).

        max_crossing_ratio(float):    The crossing ratio below which there is
            a gap.

    Returns:
        ([(float, float)], float):    Each boundary's offset along the line
        (see `project()`), between 0 and 1, and the crossing ratio of its
        minimum, lowest crossing rate first (none if there is no gap); and
        the lowest crossing ratio between the ends (infinity if no plane is
        between them).
    """

    offsets, crossings = _count_crossings(project(points, centers), selected)
    starts = numpy.maximum(offsets[:-1], 0.0)
    ends = numpy.minimum(offsets[1:], 1.0)
    # Only planes between different offsets have starts before ends.
    candidates = numpy.flatnonzero(ends > starts)
    if candidates.size == 0:
        return [], numpy.inf
    ratios = _get_crossing_ratios(
        crossings, offsets[1:] > offsets[:-1], candidates
    )
    smaller = numpy.minimum(candidates + 1, offsets.size - 1 - candidates)
    boundaries = []
    for lowest, members in _find_minima(
        crossings[candidates] / smaller,
        ratios < max_crossing_ratio,
        max_crossing_ratio,
    ):
        stretch = _find_widest_stretch(
            candidates[
                members & _find_ties(crossings[candidates], smaller, lowest)
            ],
            candidates,
            starts,
            ends,
        )
        boundaries.append((float(0.5 * sum(stretch)), float(ratios[lowest])))
    return boundaries, float(ratios.min())
