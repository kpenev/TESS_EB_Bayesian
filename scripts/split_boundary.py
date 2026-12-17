"""
Whether the two halves of a step 1a split have a gap, and where (TEC-164).

A split's direction comes from a 2-means run: the line joining its centers.
Its boundary is a plane across that line, like 2-means's, but not
necessarily halfway: 2-means puts it at the midpoint, which can be in the
tail of a large, wide half even when a clean gap lies nearer the other. The
plane goes where walkers cross least for the number of positions beyond it,
if that is rare enough to be a gap (see `place_boundary()`).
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
            `walker_groups._bisect()`): the 2-means run (``kmeans``), whose
            centers give the direction, the ``mean`` and ``scale`` that
            standardize points for it, and the boundary's ``offset`` along
            the line between the centers (see `project()`).

        points(array):    The points, one per row.

    Returns:
        array:    Whether each point is beyond the split's boundary.
    """

    return (
        project(
            (points - classifier["mean"]) / classifier["scale"],
            classifier["kmeans"].cluster_centers_,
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


def _get_crossing_ratios(crossings, separate, planes):
    """
    Return how rarely each plane is crossed compared to its larger half.

    The crossing rate of a plane is the number of crossings per position in
    the smaller half. Within one mode it is lowest at the mode's center, where
    the smaller half is largest. So a plane is compared to the crossing rate
    at the center of its larger half: the plane at the median of the larger
    half's positions, counting only those as its halves. The ratio is about 1
    or more for planes within one mode, and near 0 for a gap that walkers
    rarely cross.

    Args:
        crossings(array):    The crossings of the plane after each position in
            order along the line but the last (see `_count_crossings()`).

        separate(array):    Whether each plane is between different offsets.

        planes(array):    The (indices of the) planes to return.

    Returns:
        array:    The ratio of each of ``planes``; infinity if its larger half's
        center is never crossed.
    """

    in_first = planes + 1
    in_second = crossings.size + 1 - in_first
    first_is_larger = in_first >= in_second
    larger = numpy.where(first_is_larger, in_first, in_second)
    # The larger half's positions start here in the order along the line.
    start = numpy.where(first_is_larger, 0, in_first)
    # The last plane between different offsets up to the median.
    center = numpy.maximum.accumulate(
        numpy.where(separate, numpy.arange(separate.size), -1)
    )[start + larger // 2 - 1]
    before_center = center + 1 - start
    center_half = numpy.minimum(before_center, larger - before_center)
    valid = center_half > 0
    valid[valid] = crossings[center[valid]] > 0
    ratios = numpy.full(planes.size, numpy.inf)
    ratios[valid] = (
        crossings[planes[valid]]
        / numpy.minimum(in_first, in_second)[valid]
        * center_half[valid]
        / crossings[center[valid]]
    )
    return ratios


def _find_ties(crossings, smaller, ratios):
    """
    Return which planes are crossed as rarely as the one with lowest ratio.

    The numbers of crossings can be small, so a plane ties with the one with
    the lowest ratio if its number of crossings is above what the crossing
    rate of that one gives for its smaller half by at most twice the Poisson
    noise (of the difference).

    Args:
        crossings(array):    The number of crossings of each plane.

        smaller(array):    The number of positions in its smaller half.

        ratios(array):    Its crossing ratio (see `_get_crossing_ratios()`).

    Returns:
        array:    Whether each plane ties (always for the lowest one).
    """

    lowest = ratios.argmin()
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


def place_boundary(points, selected, centers, max_crossing_ratio):
    """
    Return where a split's boundary goes, if there is a gap between its halves.

    Of the planes between the two halves' means, those crossed rarely enough
    for a gap are allowed: their crossing ratio (see
    `_get_crossing_ratios()`) is below ``max_crossing_ratio``. The boundary
    goes to the middle of the widest stretch of the line with only allowed
    planes that tie with the lowest ratio (see `_find_ties()`): a sliver
    within a group of walkers that barely move may happen to be crossed less
    than a wide gap (TEC-164 comment of 2026-12-17).

    Args:
        points(array):    The group's standardized positions, one per row, in
            the order of the true entries of ``selected``.

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

        centers(array):    The means of the two halves (the 2-means run's
            centers).

        max_crossing_ratio(float):    The crossing ratio below which there is
            a gap.

    Returns:
        (float or None, float):    The boundary's offset along the line (see
        `project()`), between 0 and 1, or None if there is no gap; and the
        lowest crossing ratio between the means (infinity if no plane is
        between them).
    """

    offsets, crossings = _count_crossings(project(points, centers), selected)
    separate = offsets[1:] > offsets[:-1]
    starts = numpy.maximum(offsets[:-1], 0.0)
    ends = numpy.minimum(offsets[1:], 1.0)
    candidates = numpy.flatnonzero(separate & (ends > starts))
    if candidates.size == 0:
        return None, numpy.inf
    ratios = _get_crossing_ratios(crossings, separate, candidates)
    lowest_ratio = float(ratios.min())
    if not lowest_ratio < max_crossing_ratio:
        return None, lowest_ratio
    start, end = _find_widest_stretch(
        candidates[
            (ratios < max_crossing_ratio)
            & _find_ties(
                crossings[candidates],
                numpy.minimum(candidates + 1, offsets.size - 1 - candidates),
                ratios,
            )
        ],
        candidates,
        starts,
        ends,
    )
    return float(0.5 * (start + end)), lowest_ratio
