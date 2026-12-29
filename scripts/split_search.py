"""
Where to look for the gaps between groups of walkers (TEC-164).

The gap between two groups can be narrow and at any angle, and it only shows as
a gap along a line close enough to the direction across it. So the search has
three steps:

1.  Along lines at many angles in the plane of every pair of parameters, and
    along the directions in which walkers move slowest (`slow_directions.py`),
    find the dips of the density of the walkers' moves (`split_boundary.py`).
    The limit on their depth is loose: they only are where to start from.

2.  From each dip, turn the boundary to the plane that best separates the
    positions clearly on either side of it, using all parameters.

3.  Measure how low the density of moves gets between the two sides along the
    line across the turned boundary. Only this decides whether it is a gap.
"""

from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import logging
from multiprocessing import get_context

import numpy
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from slow_directions import get_line, get_slow_directions
from split_boundary import Moves, find_dips, find_gap, project

_logger = logging.getLogger(__name__)

Dip = namedtuple("Dip", ["line", "offset", "ratio", "source", "in_smaller"])
Dip.__doc__ = """
A place from which to look for a gap.

Attributes:
    line(array):    The two ends of the line it is along, one per row.

    offset(float):    Where along the line it is (see `split_boundary`).

    ratio(float):    How deep it is (see `split_boundary.find_dips()`).

    source(str):    Which line that is, for the log.

    in_smaller(array):    Which of the points chosen for comparing dips are on
        the side with fewer of them, as packed bits.
"""

# What the worker processes work on, set as they start: they share its memory
# with the process that starts them.
_shared = {}


def _start_worker(function, arguments):
    """Set what a worker process does, on a single thread."""

    threadpool_limits(1)
    _shared.update(function=function, arguments=arguments)


def _run_shared(item):
    """Do what the worker process was started for on one item."""

    return _shared["function"](item, *_shared["arguments"])


def _map_parallel(function, items, arguments, num_parallel):
    """
    Return the results of a function for each item, found in parallel.

    Args:
        function(callable):    Called with an item and ``arguments``.

        items(list):    The items.

        arguments(tuple):    The other arguments, which can be large: they are
            not copied to the processes.

        num_parallel(int):    The number of processes. With 1 none are started,
            so it also works within a worker process.

    Returns:
        list:    The results, in the order of ``items``.
    """

    num_parallel = min(num_parallel, len(items))
    if num_parallel <= 1:
        return [function(item, *arguments) for item in items]
    with ProcessPoolExecutor(
        num_parallel,
        mp_context=get_context("fork"),
        initializer=_start_worker,
        initargs=(function, arguments),
    ) as pool:
        return list(pool.map(_run_shared, items))


def _get_lines(ends, pair, num_angles=36):
    """
    Return lines at many angles in the plane of two parameters.

    The angles are equally spaced once the two parameters are scaled and
    rotated to be uncorrelated, so that the lines also resolve the narrow
    direction of two strongly correlated parameters.

    Args:
        ends(array):    The points the lines have to span, one per row.

        pair([int]):    The two parameters.

        num_angles(int):    The number of angles.

    Returns:
        [(str, array)]:    A description of each line, for the log, and its
        two ends (see `slow_directions.get_line()`).
    """

    variances, axes = numpy.linalg.eigh(
        numpy.cov(ends[:, pair].T) + 1e-12 * numpy.eye(2)
    )
    whiten = axes / numpy.sqrt(numpy.maximum(variances, 1e-12))
    lines = []
    for angle in numpy.pi * numpy.arange(num_angles) / num_angles:
        line = numpy.zeros((2, ends.shape[1]))
        line[:, pair] = get_line(
            ends[:, pair], whiten @ [numpy.cos(angle), numpy.sin(angle)]
        )
        lines.append(
            (
                f"parameters {pair[0]} and {pair[1]} at "
                f"{numpy.degrees(angle):.0f} degrees",
                line,
            )
        )
    return lines


def _search_plane(pair, sampled, probes, min_fraction):
    """
    Return the dips along lines at many angles in the plane of two parameters.

    Args:
        pair((int, int)):    The two parameters.

        sampled((Moves, array)):    Some of the moves in the group and the
            points at their ends (see `split_boundary.Moves.sample()`).

        probes(array):    Some of the group's points, for comparing dips.

        min_fraction(float):    Dips with less than this fraction of the
            probes on one side are left out.

    Returns:
        [Dip]:    The dips.
    """

    pair = list(pair)
    moves, ends = sampled
    # The lines have no components along the other parameters.
    ends_in_plane, probes_in_plane = ends[:, pair], probes[:, pair]
    dips = []
    for source, line in _get_lines(ends, pair):
        probe_offsets = project(probes_in_plane, line[:, pair])
        for offset, ratio in find_dips(
            moves, project(ends_in_plane, line[:, pair])
        ):
            in_smaller = probe_offsets > offset
            if in_smaller.mean() > 0.5:
                in_smaller = ~in_smaller
            if in_smaller.mean() >= min_fraction:
                dips.append(
                    Dip(
                        line,
                        offset,
                        ratio,
                        source,
                        numpy.packbits(in_smaller),
                    )
                )
    return dips


def _drop_repeated(dips, max_overlap=0.8):
    """
    Return the dips that divide the group in different ways.

    Args:
        dips([Dip]):    The dips.

        max_overlap(float):    A dip is dropped if the smaller side of a deeper
            one shares more than this fraction of the points in either with
            its own.

    Returns:
        [Dip]:    Those kept, deepest first.
    """

    kept = []
    sides = numpy.zeros((0, 0), dtype=numpy.uint8)
    for dip in sorted(dips, key=lambda dip: (dip.ratio, dip.source)):
        if kept:
            shared = numpy.bitwise_count(sides & dip.in_smaller).sum(axis=1)
            either = numpy.bitwise_count(sides | dip.in_smaller).sum(axis=1)
            if (shared > max_overlap * either).any():
                continue
            sides = numpy.vstack([sides, dip.in_smaller])
        else:
            sides = dip.in_smaller[None]
        kept.append(dip)
    return kept


def _turn_boundary(item, points, seed, max_points=15000, min_points=200):
    """
    Return the line across the plane that best separates a dip's two sides.

    That is a logistic regression on all parameters, between the points beyond
    40% of the way from the dip to the median of each side. Those nearer to
    it are left out because the dip, along a line at the wrong angle, puts
    some of them on the wrong side.

    Args:
        item((int, Dip)):    The number of the dip and the dip.

        points(array):    The group's points, one per row.

        seed(int):    Together with the dip's number, seeds the choice of
            points.

        max_points(int):    At most this many random points of each side are
            used.

        min_points(int):    The fewest points a side must have.

    Returns:
        array or None:    The two ends of the line, at the medians of the two
        sides; None if a side has too few points or they are not separated.
    """

    index, dip = item
    offsets = project(points, dip.line)
    in_second = offsets > dip.offset
    sides = [
        numpy.flatnonzero(
            offsets
            < dip.offset
            - 0.4 * (dip.offset - numpy.median(offsets[~in_second]))
        ),
        numpy.flatnonzero(
            offsets
            > dip.offset + 0.4 * (numpy.median(offsets[in_second]) - dip.offset)
        ),
    ]
    if min(side.size for side in sides) < min_points:
        return None
    rng = numpy.random.default_rng([seed, index])
    chosen = [
        rng.choice(side, min(side.size, max_points), replace=False)
        for side in sides
    ]
    direction = (
        LogisticRegression(C=100.0, max_iter=300, class_weight="balanced")
        .fit(
            points[numpy.concatenate(chosen)],
            numpy.repeat([0, 1], [side.size for side in chosen]),
        )
        .coef_[0]
    )
    offsets = points @ direction
    centers = [numpy.median(offsets[side]) for side in sides]
    if centers[1] <= centers[0]:
        return None
    return numpy.outer(centers, direction) / (direction @ direction)


def _measure_gap(item, points, moves, seed, max_dip):
    """
    Return the turned line from one dip and the gap along it.

    Args:
        item((int, Dip)):    See `_turn_boundary()`.

        points(array):    The group's points, one per row.

        moves(Moves):    All moves in the group.

        seed(int):    See `_turn_boundary()`.

        max_dip(float):    See `split_boundary.find_gap()`.

    Returns:
        (array, Gap) or None:    The line and the gap, None if either could
        not be found.
    """

    line = _turn_boundary(item, points, seed)
    if line is None:
        return None
    gap = find_gap(moves, project(points, line), max_dip)
    return None if gap is None else (line, gap)


def _find_starts(points, selected, moves, rng, num_parallel):
    """
    Return the dips from which to look for gaps in a group.

    Args:
        points(array):    The group's points, one per row, in the order of the
            true entries of ``selected``.

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

        moves(Moves):    The moves in the group.

        rng(numpy.random.Generator):    Chooses the moves and the points used.

        num_parallel(int):    The number of processes.

    Returns:
        [Dip]:    Those in the planes of two parameters that divide the group
        in different ways, and all along the slow directions.
    """

    probes = points[
        rng.choice(len(points), min(20000, len(points)), replace=False)
    ]
    in_planes = _map_parallel(
        _search_plane,
        list(combinations(range(points.shape[1]), 2)),
        (
            moves.sample(points, rng),
            probes,
            # Half a walker on average: that side is usually empty.
            0.5 / selected.sum(axis=1).mean(),
        ),
        num_parallel,
    )
    dips = _drop_repeated([dip for in_plane in in_planes for dip in in_plane])
    for index, direction in enumerate(get_slow_directions(points, selected)):
        line = get_line(points, direction)
        dips.extend(
            Dip(line, offset, ratio, f"slow direction {index}", None)
            for offset, ratio in find_dips(moves, project(points, line))
        )
    return dips


def find_gaps(positions, selected, rng, config, min_moves=100):
    """
    Return the lowest density of moves near each way to divide a group.

    Args:
        positions(array):    All walker positions, shape (steps, walkers,
            parameters).

        selected(array):    Which positions are in the group, shape (steps,
            walkers).

        rng(numpy.random.Generator):    Makes the random choices.

        config:    The command line configuration (``group_max_dip`` and
            ``num_parallel``).

        min_moves(int):    A group with fewer moves of its walkers is not
            searched: there is no density of moves to speak of.

    Returns:
        [(str, Gap, dict)]:    For each: which line it was found from, the gap
        (of zero width if the density is above the limit), and what assigns
        points to its two sides (see `split_boundary.in_second_half()`).
    """

    moves = Moves.find(positions, selected)
    num_moves = (moves.first != moves.last).sum()
    if num_moves < min_moves:
        _logger.info(
            "A group of %d walkers is not searched for gaps: they made only "
            "%d moves.",
            selected.any(axis=0).sum(),
            num_moves,
        )
        return []
    points = positions[selected]
    standard = {"mean": points.mean(axis=0), "scale": points.std(axis=0)}
    standard["scale"][standard["scale"] == 0] = 1.0
    points = (points - standard["mean"]) / standard["scale"]
    dips = _find_starts(points, selected, moves, rng, config.num_parallel)
    found = _map_parallel(
        _measure_gap,
        list(enumerate(dips)),
        (points, moves, int(rng.integers(2**32)), config.group_max_dip),
        config.num_parallel,
    )
    return [
        (
            dip.source,
            result[1],
            {"line": result[0], "offset": result[1].offset, **standard},
        )
        for dip, result in zip(dips, found)
        if result is not None
    ]
