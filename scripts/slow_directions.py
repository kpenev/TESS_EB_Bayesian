"""
The directions in which a group's walkers move slowest (TEC-164).

Step 1a splits a group by planes at gaps that walkers rarely cross. The
directions across which to look for gaps are those in which walkers remember
longest where they were: the linear combinations of the parameters with the
largest autocorrelation at some lag (time-lagged independent components). If
walkers stay on their sides of a gap, the direction across it stays correlated
at any lag, however large or small the sides are and whatever their shapes.
"""

import logging

import numpy
from scipy.linalg import eigh

_logger = logging.getLogger(__name__)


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


def get_correlation_time(positions, lag, max_steps=7000, in_group=None):
    """
    Return the correlation time of the walkers' slowest direction.

    Each walker's own mean is subtracted from its positions, so this measures
    how fast walkers explore the group they are in: walkers that stay in
    different groups do not make it longer, and no splitting is needed first.

    Args:
        positions(array):    The walker positions after the burn-in, shape
            (steps, walkers, parameters).

        lag(int):    The number of steps between the positions compared. The
            correlation is taken to decay exponentially.

        max_steps(int):    Only every k-th step is used, with the smallest k
            leaving at most about this many.

        in_group(array or None):    Which positions to use, shape (steps,
            walkers); None for all.

    Returns:
        float:    The correlation time in steps; infinity if the positions
        are too few to compare any that far apart, or do not cover all
        directions.

    Raises:
        ValueError:    If positions a lag apart are not correlated: either the
            correlation time is too short to measure at this lag, or the chain
            is only a few lags long (see `get_window()`).
    """

    stride = max(1, positions.shape[0] // max_steps)
    lag = max(1, round(lag / stride))
    if positions.shape[0] <= 2 * lag * stride:
        return numpy.inf
    residuals = numpy.array(positions[::stride], dtype=float)
    used = (
        numpy.ones(residuals.shape[:2], dtype=bool)
        if in_group is None
        else in_group[::stride]
    )
    num_pairs = (used[:-lag] & used[lag:]).sum()
    if num_pairs == 0:
        return numpy.inf
    residuals[~used] = 0.0
    residuals -= residuals.sum(axis=0) / numpy.maximum(
        used.sum(axis=0), 1
    ).reshape(-1, 1)
    # Those not used do not contribute to any sum below.
    residuals[~used] = 0.0
    num_parameters = residuals.shape[-1]
    scale = numpy.sqrt((residuals**2).sum(axis=(0, 1)) / used.sum())
    if scale.min() == 0:
        return numpy.inf
    residuals /= scale
    lagged = (
        residuals[:-lag].reshape(-1, num_parameters).T
        @ residuals[lag:].reshape(-1, num_parameters)
        / num_pairs
    )
    residuals = residuals.reshape(-1, num_parameters)
    covariance = residuals.T @ residuals / used.sum()
    if numpy.linalg.eigvalsh(covariance)[0] < 1e-10:
        return numpy.inf
    correlation = eigh((lagged + lagged.T) / 2, covariance, eigvals_only=True)[
        -1
    ]
    if not 0 < correlation < 1:
        raise ValueError(
            f"The largest correlation of positions {lag * stride} steps apart "
            f"is {correlation:.3g}: no correlation time can be measured."
        )
    return -lag * stride / numpy.log(correlation)


def count_correlation_times(positions, in_group, lag_fraction=0.05):
    """
    Return how many correlation times the walkers of a group spent in it.

    The time comes out too short if walkers hardly explored the group, the
    more so the more of them there are: chains of 0.2 to 2 times measure as 2
    with 14 walkers and as 3.5 to 4.5 with 256, and those of 5 as 3.6 and 6.6.

    Args:
        positions(array):    The walker positions, shape (steps, walkers,
            parameters).

        in_group(array):    Which of them are in the group, shape (steps,
            walkers).

        lag_fraction(float):    The lag to measure the correlation time at
            (see `get_correlation_time()`), as a fraction of the steps in the
            group.

    Returns:
        float:    The steps in the group of the walker a typical position
        belongs to, over the correlation time; 0 if the positions are too few
        to tell, infinity if they are not correlated.
    """

    walkers = in_group.any(axis=0)
    in_group = in_group[:, walkers]
    stays = in_group.sum(axis=0)
    num_steps = (stays**2).sum() / stays.sum()
    try:
        return num_steps / get_correlation_time(
            positions[:, walkers], lag_fraction * num_steps, in_group=in_group
        )
    except ValueError:
        return numpy.inf


def get_window(positions, thin, num_times=5, lag=10000, min_lags=10):
    """
    Return how many of the last steps to find the groups from.

    They are the last 5 correlation times (see `get_correlation_time()`) of
    the chain, or all of it after the burn-in if that is shorter. The
    correlation time is measured on the whole chain: in a short part of it,
    each walker's mean follows the walker's slow drift.

    If it cannot be measured in a chain of only a few lags, all of the chain
    is used too: subtracting each walker's mean lowers the correlations, the
    more so the shorter the chain, and can make them all negative.

    Args:
        positions(array):    The walker positions after the burn-in
            (thinned), shape (steps, walkers, parameters).

        thin(int):    How many of the chain's steps one of these is.

        num_times(float):    How many correlation times to use.

        lag(int):    The lag at which to measure the correlation time, in
            steps of the chain.

        min_lags(float):    A chain of at least this many lags must have a
            measurable correlation time.

    Returns:
        int:    The number of (thinned) steps.

    Raises:
        ValueError:    If the correlation time of a chain of at least
            ``min_lags`` lags cannot be measured.
    """

    num_steps = positions.shape[0]
    lag = max(1, lag // thin)
    try:
        correlation_time = get_correlation_time(positions, lag)
    except ValueError as error:
        if num_steps >= min_lags * lag:
            raise
        _logger.warning(
            "Using all %d steps after the burn-in, too few to measure the "
            "correlation time: %s",
            num_steps * thin,
            error,
        )
        correlation_time = numpy.inf
    window = int(min(num_steps, numpy.ceil(num_times * correlation_time)))
    _logger.info(
        "Correlation time of the slowest direction: %.0f steps. Groups are "
        "found from the last %d of the %d steps after the burn-in.",
        correlation_time * thin,
        window * thin,
        num_steps * thin,
    )
    return window


def get_line(points, direction):
    """
    Return the ends of the line along which to look for a gap.

    Args:
        points(array):    The group's (standardized) positions, one per row.

        direction(array):    The direction of the line.

    Returns:
        array:    The two ends, one per row, for
        `split_boundary.project()`: where the positions along the line start
        and end.
    """

    offsets = points @ direction
    return numpy.outer([offsets.min(), offsets.max()], direction) / (
        direction @ direction
    )
