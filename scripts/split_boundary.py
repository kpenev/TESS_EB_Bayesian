"""
Where along a line a group of walker positions has gaps (TEC-164).

A gap is a place that walkers rarely move across. How rarely is measured by
the density of their moves: the time a walker spends at a position is spread
evenly over the paths of its moves to and from that position. So a move adds
the time it accounts for divided by its length to the density everywhere
between its ends, and the density at a plane is the number of moves across it,
each weighted that way. Unlike a density of the positions, it needs no bins or
kernel, and it is not zero between two places that walkers keep jumping
between. The time of a walker that never moves counts where the walker is.
"""

from collections import namedtuple

import numpy

Gap = namedtuple("Gap", ["offset", "dip", "width"])
Gap.__doc__ = """
Where a line crosses the lowest density of moves between two sides of a group.

Attributes:
    offset(float):    Where the boundary goes along the line (see `project()`).

    dip(float):    The lowest density relative to that typical of the sides
        (see `find_gap()`).

    width(float):    How long the stretch around the boundary with a density
        below the limit is, as a fraction of the distance between the two ends
        of the line; 0 if there is none, so no gap.
"""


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


class Moves:
    """
    The moves of walkers within a group.

    A walker that never moves has one, from its position to itself: otherwise
    nothing would show that there is a walker beyond a gap.

    Attributes:
        first(array):    The row of the position each move starts from.

        last(array):    The row of the position it ends at.

        time(array):    The time it accounts for: half of the steps spent at
            each of the two positions.
    """

    def __init__(self, first, last, time):
        """Set the attributes (see the class)."""

        self.first = first
        self.last = last
        self.time = time

    @classmethod
    def find(cls, positions, selected):
        """
        Return the moves between the positions of a group.

        Args:
            positions(array):    All walker positions, shape (steps, walkers,
                parameters).

            selected(array):    Which positions are in the group, shape
                (steps, walkers). A move has both its ends in the group.

        Returns:
            Moves:    The moves, with rows in the order of the true entries of
            ``selected``.
        """

        num_steps = selected.shape[0]
        rows = numpy.full(selected.shape, -1)
        rows[selected] = numpy.arange(selected.sum())
        moves = [(numpy.zeros(0, dtype=int),) * 2 + (numpy.zeros(0),)]
        for walker in range(selected.shape[1]):
            path = positions[:, walker]
            # The step at which the walker arrives at each of its positions.
            arrivals = numpy.concatenate(
                [
                    [0],
                    numpy.flatnonzero((path[1:] != path[:-1]).any(axis=1)) + 1,
                ]
            )
            stays = numpy.diff(arrivals, append=num_steps).astype(float)
            visited = rows[arrivals, walker]
            if arrivals.size == 1:
                stays, visited = stays.repeat(2), visited.repeat(2)
            within = (visited[:-1] >= 0) & (visited[1:] >= 0)
            moves.append(
                (
                    visited[:-1][within],
                    visited[1:][within],
                    (0.5 * (stays[:-1] + stays[1:]))[within],
                )
            )
        return cls(*(numpy.concatenate(parts) for parts in zip(*moves)))

    def sample(self, points, rng, max_moves=200000):
        """
        Return random moves and the points at their ends only.

        The walkers that never move are always included.

        Args:
            points(array):    The group's points, one per row.

            rng(numpy.random.Generator):    Chooses the moves.

            max_moves(int):    How many to choose (all if there are fewer).

        Returns:
            (Moves, array):    The moves, and the points their rows refer to.
        """

        moving = self.first != self.last
        chosen = numpy.flatnonzero(moving)
        if chosen.size > max_moves:
            chosen = rng.choice(chosen, max_moves, replace=False)
        chosen = numpy.concatenate([chosen, numpy.flatnonzero(~moving)])
        rows = numpy.arange(chosen.size)
        return (
            Moves(
                rows,
                numpy.where(moving[chosen], rows + chosen.size, rows),
                self.time[chosen],
            ),
            points[numpy.concatenate([self.first[chosen], self.last[chosen]])],
        )

    def get_density(self, offsets, places):
        """
        Return the density of the moves at places along a line.

        Args:
            offsets(array):    The offset along the line of each of the
                group's positions (see `project()`).

            places(array):    Where to find the density: equally spaced
                offsets.

        Returns:
            array:    The time per unit of length at each place.
        """

        spacing = places[1] - places[0]
        ends = offsets[self.first], offsets[self.last]
        # So that a walker that never moves counts at one place.
        margin = numpy.where(self.first == self.last, 0.5 * spacing, 0.0)
        lower = numpy.minimum(*ends) - margin
        upper = numpy.maximum(*ends) + margin
        contributions = self.time / numpy.maximum(upper - lower, 1e-6 * spacing)
        # The number of moves over each place, and their contributions.
        changes = numpy.zeros((2, places.size + 1))
        for end, sign in ((lower, 1.0), (upper, -1.0)):
            # The first place at or after the end.
            index = numpy.clip(
                numpy.ceil((end - places[0]) / spacing), 0, places.size
            ).astype(int)
            changes[0] += sign * numpy.bincount(
                index, minlength=places.size + 1
            )
            changes[1] += sign * numpy.bincount(
                index, contributions, places.size + 1
            )
        num_moves, density = numpy.cumsum(changes, axis=1)[:, :-1]
        # Rounding leaves the sum of contributions slightly off zero.
        return numpy.where(num_moves > 0, numpy.maximum(density, 0.0), 0.0)


def _get_lower_peaks(density):
    """Return the lower of the highest densities up to and from each place."""

    return numpy.minimum(
        numpy.maximum.accumulate(density),
        numpy.maximum.accumulate(density[::-1])[::-1],
    )


def _find_minima(density, max_ratio):
    """
    Return the separate minima of the density (see `find_dips()`).

    Args:
        density(array):    The density at each place along a line.

        max_ratio(float):    See `find_dips()`.

    Returns:
        [int]:    The index of the place of each minimum.
    """

    minima = []
    pending = [(0, density.size)]
    while pending:
        start, stop = pending.pop()
        peaks = _get_lower_peaks(density[start:stop])
        ratios = numpy.full(stop - start, numpy.inf)
        numpy.divide(density[start:stop], peaks, out=ratios, where=peaks > 0)
        if ratios.min() > max_ratio:
            continue
        lowest = numpy.flatnonzero(ratios == ratios.min())
        middle = start + int(lowest[lowest.size // 2])
        minima.append(middle)
        pending.extend(((start, middle + 1), (middle, stop)))
    return minima


def find_dips(moves, offsets, max_ratio=0.5, width=0.05, num_places=801):
    """
    Return the separate dips of the density of moves between a line's ends.

    These are only places from which to look for a gap, so the limit on their
    depth is loose. The deepest is found first, then the deepest on each side
    of it, and so on.

    Args:
        moves(Moves):    The moves in the group.

        offsets(array):    The offset along the line of each of the group's
            positions, 0 for the first and 1 for the last.

        max_ratio(float):    The largest ratio of the density at a dip to the
            highest one on either side of it.

        width(float):    The density is averaged over this much of the line.

        num_places(int):    The number of places at which to find it.

    Returns:
        [(float, float)]:    The offset of each dip, and the ratio of its
        density to the lower of the highest densities on the two sides of it.
    """

    places = numpy.linspace(0.0, 1.0, num_places)
    num_averaged = max(1, round(width * (num_places - 1)))
    density = numpy.convolve(
        moves.get_density(offsets, places),
        numpy.full(num_averaged, 1.0 / num_averaged),
        "same",
    )
    dips = _find_minima(density, max_ratio)
    peaks = _get_lower_peaks(density)
    return [
        (float(places[dip]), float(density[dip] / peaks[dip])) for dip in dips
    ]


def _get_typical_density(moves, offsets, side):
    """Return the median density in the middle half of one side of a line."""

    ends = numpy.quantile(offsets[side], [0.25, 0.75])
    if ends[0] == ends[1]:
        return numpy.inf
    return float(
        numpy.median(moves.get_density(offsets, numpy.linspace(*ends, 51)))
    )


def find_gap(moves, offsets, max_dip, min_positions=200):
    """
    Return the gap between the two sides of a group along a line.

    The density of moves is averaged over a tenth of the distance between the
    ends of the line, and divided by that typical of the sparser side (the
    median over the middle half of its positions). There is a gap where this
    is below ``max_dip``. The boundary goes to the middle of the widest such
    stretch.

    Args:
        moves(Moves):    The moves in the group.

        offsets(array):    The offset along the line of each of the group's
            positions, 0 and 1 at the centers of the two sides.

        max_dip(float):    The limit on the relative density.

        min_positions(int):    The fewest positions a side must have.

    Returns:
        Gap or None:    The gap, with a zero width and the lowest density if it
        is above the limit; None if a side has too few positions.
    """

    # The averages are over 101 places: 100 intervals of a thousandth.
    places = numpy.linspace(-0.05, 1.05, 1101)
    totals = numpy.cumsum(moves.get_density(offsets, places))
    totals = numpy.concatenate([[0.0], totals])
    density = (totals[101:] - totals[:-101]) / 101
    places = places[50:-50]
    lowest = numpy.flatnonzero(density == density.min())
    offset = float(places[lowest[lowest.size // 2]])
    in_second = offsets > offset
    if min(in_second.sum(), (~in_second).sum()) < min_positions:
        return None
    # A side whose walkers never move has no typical density: the other counts.
    typical = [
        _get_typical_density(moves, offsets, side)
        for side in (~in_second, in_second)
    ]
    density /= min((value for value in typical if value > 0), default=numpy.inf)
    edges = numpy.flatnonzero(
        numpy.diff(density < max_dip, prepend=False, append=False)
    ).reshape(-1, 2)
    if edges.size == 0:
        return Gap(offset, float(density.min()), 0.0)
    start, stop = edges[numpy.argmax(edges[:, 1] - edges[:, 0])]
    return Gap(
        float(0.5 * (places[start] + places[stop - 1])),
        float(density[start:stop].min()),
        float((stop - start) * (places[1] - places[0])),
    )
