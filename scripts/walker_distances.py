"""
Distances between MCMC walkers, relative to how far each walker moves.

Used to find walkers that never exchange (postprocess.py, step 1b of
TEC-142) and to test whether a local chain leaks into other groups
(local_chain.py).
"""

from itertools import combinations

import numpy
from scipy.spatial.distance import cdist


def whiten(points, eigenvalue_floor=1e-6):
    """
    Return points in coordinates whitened by their own covariance.

    Each parameter is first standardized (so the parameters' very different
    scales do not matter), then the correlation matrix is whitened. Its
    eigenvalues are floored at ``eigenvalue_floor``, so constant or exactly
    degenerate parameters do not break the transformation; thin directions
    above the floor count fully, as they should (they are thin because the
    data constrain them).

    Args:
        points(array):    The positions, one per row.

    Returns:
        callable:    Transforms positions (one per row) to the whitened
            coordinates.
    """

    mean = points.mean(axis=0)
    scale = points.std(axis=0)
    scale[scale == 0] = 1.0
    eigenvalues, eigenvectors = numpy.linalg.eigh(
        numpy.atleast_2d(numpy.cov(((points - mean) / scale).T))
    )
    transform = eigenvectors / numpy.sqrt(
        numpy.maximum(eigenvalues, eigenvalue_floor)
    )
    return lambda values: ((values - mean) / scale) @ transform


def _whiten_by_covariance(covariance, eigenvalue_floor=1e-6):
    """
    Return the matrix that whitens differences, as `whiten()` does.

    Args:
        covariance(array):    The covariance to whiten by.

        eigenvalue_floor(float):    See `whiten()`.

    Returns:
        array:    Differences between positions (one per row) times this are
        in the whitened coordinates.
    """

    scale = numpy.sqrt(numpy.diag(covariance))
    scale[scale == 0] = 1.0
    eigenvalues, eigenvectors = numpy.linalg.eigh(
        covariance / numpy.outer(scale, scale)
    )
    return (
        eigenvectors
        / numpy.sqrt(numpy.maximum(eigenvalues, eigenvalue_floor))
        / scale[:, None]
    )


def _get_closest_approach(first, second):
    """Return two walkers' closest approach over the larger spread."""

    spread = max(
        numpy.median(numpy.linalg.norm(points - points.mean(axis=0), axis=1))
        for points in (first, second)
    )
    with numpy.errstate(divide="ignore"):
        return numpy.divide(cdist(first, second).min(), spread)


def get_walker_distances(
    walker_positions, rng, max_points, fallback, min_positions
):
    """
    Return the closest approach between every pair of walkers, per spread.

    Each pair's closest approach is divided by the larger of the two walkers'
    spreads (median distance of a walker's positions from their mean), so it
    says whether the walkers came within each other's range of motion:
    walkers sampling one region come within a fraction of their spread of
    each other, while walkers each stuck in its own hole stay many spreads
    apart.

    Distances are in coordinates whitened by how the two walkers move: the
    mean of their covariances, or the covariance of the one with at least
    ``min_positions`` distinct positions. The covariance of all walkers would
    not do: the distance between two holes widens it along that very
    direction.

    A walker with fewer positions does not tell how wide its surroundings are
    in every direction. If neither has enough, the distances are whitened by
    ``fallback``.

    Args:
        walker_positions([array]):    The positions of each walker, one per
            row.

        rng(numpy.random.Generator):    Chooses the positions used.

        max_points(int):    Each walker's approach and spread are found from
            at most this many of its distinct positions, chosen at random.

        fallback(array):    The covariance for pairs of walkers that both
            have too few positions.

        min_positions(int):    How many distinct positions a walker needs for
            its covariance to be used.

    Returns:
        array:    The closest approach of each pair of walkers divided by the
            larger of their spreads (infinite on the diagonal), shape
            (walkers, walkers).
    """

    subsets = []
    covariances = []
    for points in walker_positions:
        points = numpy.unique(points, axis=0)
        covariances.append(
            numpy.cov(points.T) if len(points) >= min_positions else None
        )
        if len(points) > max_points:
            points = points[rng.choice(len(points), max_points, replace=False)]
        subsets.append(points)
    fallback_transform = _whiten_by_covariance(fallback)
    result = numpy.full((len(subsets), len(subsets)), numpy.inf)
    for first, second in combinations(range(len(subsets)), 2):
        known = [
            covariances[walker]
            for walker in (first, second)
            if covariances[walker] is not None
        ]
        transform = (
            _whiten_by_covariance(sum(known) / len(known))
            if known
            else fallback_transform
        )
        result[first, second] = result[second, first] = _get_closest_approach(
            subsets[first] @ transform, subsets[second] @ transform
        )
    return result
