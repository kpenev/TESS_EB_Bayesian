"""
The directions in which a group's walkers move slowest (TEC-164).

Step 1a splits a group by planes at gaps that walkers rarely cross. The
directions across which to look for gaps are those in which walkers remember
longest where they were: the linear combinations of the parameters with the
largest autocorrelation at some lag (time-lagged independent components). If
walkers stay on their sides of a gap, the direction across it stays correlated
at any lag, however large or small the sides are and whatever their shapes.
"""

import numpy


def _get_covariances(points, pairs, block_size=100000):
    """
    Return the covariances of positions and of positions a lag apart.

    All walkers are pooled about the mean of the group, not each walker about
    its own: walkers that stay in different places are what makes a direction
    slow.

    Args:
        points(array):    The group's positions, one per row.

        pairs((array, array)):    The rows of the earlier and of the later
            position of each pair.

        block_size(int):    How many pairs to add at a time.

    Returns:
        (array, array):    The covariance of the positions in pairs, and the
        one between the positions of a pair, made symmetric.
    """

    mean = 0.5 * (points[pairs[0]].mean(axis=0) + points[pairs[1]].mean(axis=0))
    covariances = numpy.zeros((2, mean.size, mean.size))
    for start in range(0, pairs[0].size, block_size):
        block = slice(start, start + block_size)
        early, late = (points[rows[block]] - mean for rows in pairs)
        covariances[0] += early.T @ early + late.T @ late
        cross = early.T @ late
        covariances[1] += cross + cross.T
    return tuple(covariances / (2 * pairs[0].size))


def get_slow_directions(points, selected, min_eigenvalue=1e-10):
    """
    Return the slowest direction of a group's walkers at each of many lags.

    The lags are half the steps, a quarter, and so on down to one step (those
    that no walker has two positions in the group apart are skipped). At each
    lag, the direction is the v with the largest correlation v C(lag) v /
    v C(0) v between a walker's positions that many steps apart, with C as in
    `_get_covariances()`. It is the solution of an eigenvalue problem, so
    there are no local maxima to search for, and it does not depend on the
    scales or the correlations of the parameters. A gap across another
    direction is found once the group is split across this one.

    Args:
        points(array):    The group's (standardized) positions, one per row,
            in the order of the true entries of ``selected``.

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

        min_eigenvalue(float):    Combinations of the parameters with less
            than this fraction of the largest variance are left out: the
            positions do not span them.

    Returns:
        [array]:    The direction at each lag, longest first, with its largest
        component positive.
    """

    rows = numpy.full(selected.shape, -1)
    rows[selected] = numpy.arange(points.shape[0])
    directions = []
    lag = selected.shape[0]
    while lag > 1:
        lag //= 2
        in_pair = selected[:-lag] & selected[lag:]
        if not in_pair.any():
            continue
        covariance, lagged = _get_covariances(
            points, (rows[:-lag][in_pair], rows[lag:][in_pair])
        )
        variances, axes = numpy.linalg.eigh(covariance)
        spanned = variances > min_eigenvalue * variances[-1]
        whiten = axes[:, spanned] / numpy.sqrt(variances[spanned])
        slowest = numpy.linalg.eigh(whiten.T @ lagged @ whiten)[1][:, -1]
        direction = whiten @ slowest
        directions.append(
            direction * numpy.sign(direction[numpy.abs(direction).argmax()])
        )
    return directions


def get_line(points, direction):
    """
    Return the ends of the line along which to look for a gap.

    Args:
        points(array):    The group's (standardized) positions, one per row.

        direction(array):    The direction of the line.

    Returns:
        array:    The two ends, one per row, for
        `split_boundary.place_boundary()`: where the positions along the line
        start and end.
    """

    offsets = points @ direction
    return numpy.outer([offsets.min(), offsets.max()], direction) / (
        direction @ direction
    )
