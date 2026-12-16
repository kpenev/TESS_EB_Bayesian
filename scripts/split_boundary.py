"""
Where the boundary of a step 1a split goes (TEC-164).

A split's direction comes from a 2-means run: the line joining its centers.
Its boundary is a plane across that line, like 2-means's, but not
necessarily halfway: 2-means puts it at the midpoint, which can be in the
tail of a large, wide half even when a clean gap lies nearer the other. The
plane goes where walkers cross it least.
"""

import numpy


def project(points, centers):
    """
    Return where points are along the line joining two centers.

    Elementwise products and a sum per row (not a matrix product), so a
    point's value does not depend on how many points are projected with it:
    a split's labels and its replay in `in_second_half()` agree exactly.

    Args:
        points(array):    The (standardized) points, one per row.

        centers(array):    The two centers, one per row.

    Returns:
        array:    The offset of each point along the line, 0 at the first
        center and 1 at the second.
    """

    axis = centers[1] - centers[0]
    return ((points - centers[0]) * axis).sum(axis=1) / (axis @ axis)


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


def _get_crossing_rates(offsets, selected, planes):
    """
    Return the crossing rate of planes across the line between the means.

    The rate is the number of walker moves across a plane per position in
    the smaller half it leaves, as `walker_groups._bisect()` ranks splits
    (not per move, which would favour a plane that cuts off a thinly visited
    edge).

    Args:
        offsets(array):    The offset of each position along the line (see
            `project()`), shape (steps, walkers); only those of the group's
            positions are used.

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

        planes(array):    The offsets of the planes; positions at a plane's
            offset are in its first half.

    Returns:
        array:    The crossing rate of each plane (infinity if a half is
        empty).
    """

    # A walker's move within the group crosses every plane between its ends:
    # those at or above the lower end and below the upper one.
    moved = selected[:-1] & selected[1:]
    ends = numpy.sort(
        numpy.stack([offsets[:-1][moved], offsets[1:][moved]]), axis=0
    )
    crossings = numpy.searchsorted(
        numpy.sort(ends[0]), planes, side="right"
    ) - numpy.searchsorted(numpy.sort(ends[1]), planes, side="right")
    values = numpy.sort(offsets[selected])
    in_first = numpy.searchsorted(values, planes, side="right")
    smaller = numpy.minimum(in_first, values.size - in_first)
    return numpy.where(
        smaller > 0, crossings / numpy.maximum(smaller, 1), numpy.inf
    )


def place_boundary(points, selected, centers):
    """
    Return where a split's boundary goes: where walkers cross it least.

    Of the planes strictly between the two halves' means, the boundary is
    one with the lowest crossing rate (see `_get_crossing_rates()`). Planes
    between two consecutive positions put the same positions on each side,
    so the lowest rate holds over a stretch (e.g. across an empty gap); the
    boundary goes to its middle. If it holds over several separate
    stretches, the one nearest the midpoint (2-means's boundary) is taken.

    Args:
        points(array):    The group's standardized positions, one per row, in
            the order of the true entries of ``selected``.

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

        centers(array):    The means of the two halves (the 2-means run's
            centers).

    Returns:
        float:    The boundary's offset along the line (see `project()`),
        between 0 and 1.
    """

    offsets = numpy.full(selected.shape, numpy.nan)
    offsets[selected] = project(points, centers)
    values = offsets[selected]
    # The stretches between consecutive positions (and the means) strictly
    # between the means, each evaluated at its start.
    edges = numpy.unique(
        numpy.concatenate(([0.0, 1.0], values[(values > 0) & (values < 1)]))
    )
    rates = _get_crossing_rates(offsets, selected, edges[:-1])
    lowest = numpy.flatnonzero(rates == rates.min())
    runs = numpy.split(lowest, numpy.flatnonzero(numpy.diff(lowest) > 1) + 1)
    return min(
        (0.5 * (edges[run[0]] + edges[run[-1] + 1]) for run in runs),
        key=lambda middle: abs(middle - 0.5),
    )
