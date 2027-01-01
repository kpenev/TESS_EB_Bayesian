"""
Test that the starting walkers of local chains cover every direction.

The groups are toys in 21 parameters with very different widths. Criteria,
fixed beforehand, each for 200 seeds:

1.  In a group like that of TIC 269852699 (178 distinct positions, those of two
    resident walkers spanning 10 directions, the few of 8 visitors 5 more), the
    chosen positions miss some of the 15 directions for some seeds, but the
    starting walkers are always independent.

2.  So they are for groups of 1, 2, 10 and 40 distinct positions.

3.  In every direction, the starting walkers spread by at least 0.3 of the
    offset given in directions not covered (0.001 widths). (The least-spread
    direction of 64 random points in 21 dimensions has 1 - sqrt(21 / 64) =
    0.43 of their true spread.)

4.  Walkers only get offsets in directions their positions do not cover: none
    if 40 positions cover all.

5.  Walkers that share a position part: 300 steps after starting from 40
    positions, no two of the 64 are at the same one.

6.  All of fewer than 64 positions are used, each as often as any other or once
    more.

Run from the repository with PYTHONPATH=scripts (seconds).
"""

import numpy
from emcee import EnsembleSampler, walkers_independent

from local_chain import get_starting_walkers

_num_parameters = 21
_num_walkers = 64


def make_positions(num_positions, num_directions, rng):
    """
    Return positions spread by 1 along the first axes, in units of widths.

    Args:
        num_positions(int):    How many positions.

        num_directions(int):    How many axes they spread along.

        rng(numpy.random.Generator):    Draws the positions.

    Returns:
        array:    The positions, one per row.
    """

    positions = numpy.zeros((num_positions, _num_parameters))
    positions[:, :num_directions] = rng.normal(
        size=(num_positions, num_directions)
    )
    return positions


def start(positions, owners, widths, rng):
    """
    Return starting walkers in units of widths, all positions being allowed.

    Args:
        positions(array):    The group's positions in units of widths.

        owners(array):    The main-chain walker of each.

        widths(array):    The large group's width in each parameter.

        rng(numpy.random.Generator):    Chooses the starting walkers.

    Returns:
        array:    The starting walkers, one per row.
    """

    walkers = get_starting_walkers(
        {"positions": positions * widths, "owners": owners, "widths": widths},
        _num_walkers,
        rng,
        lambda points: numpy.zeros(len(points)),
    )
    assert walkers_independent(walkers)
    return walkers / widths


def get_smallest_spread(points):
    """Return the spread of points along their least-spread direction."""

    return numpy.linalg.svd(points - points.mean(axis=0))[1][-1] / numpy.sqrt(
        len(points)
    )


def check_visitors(widths, num_seeds=200):
    """Test a group some of whose directions only visitors cover."""

    num_missed = 0
    smallest = numpy.inf
    for seed in range(num_seeds):
        rng = numpy.random.default_rng(seed)
        positions = make_positions(178, 10, rng)
        # The last 21 are the visitors'. Five of them are each the only one
        # off in some direction.
        positions[157:162, 10:15] = numpy.eye(5)
        owners = numpy.append(
            numpy.repeat([0, 1], [80, 77]), 2 + numpy.arange(21) % 8
        )
        walkers = start(positions, owners, widths, rng)
        # Offsets are 0.001, positions off by 1.
        num_missed += (abs(walkers[:, 10:15]).max(axis=0) < 0.1).any()
        smallest = min(smallest, get_smallest_spread(walkers))
    print(
        f"Visitors: some of their directions missed for {num_missed} of "
        f"{num_seeds} seeds, smallest spread {smallest:.2g} widths."
    )
    assert num_missed > 0
    assert smallest > 3e-4


def check_few(num_positions, widths, num_seeds=200):
    """Test a group of few distinct positions."""

    smallest = numpy.inf
    for seed in range(num_seeds):
        rng = numpy.random.default_rng(seed)
        positions = make_positions(num_positions, _num_parameters, rng)
        walkers = start(positions, numpy.arange(num_positions) % 3, widths, rng)
        smallest = min(smallest, get_smallest_spread(walkers))
        distances = abs(walkers[:, None] - positions).max(axis=-1)
        if num_positions == 40:
            assert distances.min(axis=1).max() < 1e-12
        uses = numpy.bincount(distances.argmin(axis=1), minlength=num_positions)
        assert uses.min() > 0 and uses.max() - uses.min() <= 1
    print(
        f"{num_positions} positions: smallest spread {smallest:.2g} widths, "
        f"{len(numpy.unique(walkers, axis=0))} distinct walkers."
    )
    assert smallest > 3e-4


def check_parting(widths):
    """Test that walkers sharing a position part."""

    rng = numpy.random.default_rng(0)
    walkers = start(
        make_positions(40, _num_parameters, rng),
        numpy.arange(40) % 3,
        widths,
        rng,
    )
    sampler = EnsembleSampler(
        _num_walkers, _num_parameters, lambda point: -0.5 * (point**2).sum()
    )
    numpy.random.seed(0)
    final = sampler.run_mcmc(walkers, 300).coords
    counts = [len(numpy.unique(each, axis=0)) for each in (walkers, final)]
    print(f"Distinct walkers: {counts[0]} at the start, {counts[1]} after.")
    assert counts[0] < _num_walkers
    assert counts[1] == _num_walkers


def main():
    """Run the test."""

    widths = numpy.logspace(-6, 0, _num_parameters)
    check_visitors(widths)
    for num_positions in (1, 2, 10, 40):
        check_few(num_positions, widths)
    check_parting(widths)
    print("PASS")


if __name__ == "__main__":
    main()
