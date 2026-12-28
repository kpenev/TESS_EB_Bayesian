"""
Test which part of the main chain groups are found from (TEC-164, step 1).

The walkers of a toy chain move independently, each parameter as a first-order
autoregressive process with a known correlation time, about one of two centers
far apart, which no walker leaves. Criteria, fixed beforehand:

1.  The correlation time is that of the slowest parameter within 15%, although
    the parameters are mixed linearly and walkers never change centers.

2.  The window is 5 measured correlation times, or the whole chain if it is
    shorter. (In a chain of only a few true ones, the walkers' own means follow
    the slow drift, and the measured one is too short.)

3.  The region rule, built from the window alone, gives every earlier position
    the region of its center, and leaves the labels of the window unchanged.

4.  A half that only holds walkers before the window is not a group.

Run from scripts/ with PYTHONPATH=. (about a minute).
"""

import logging
from types import SimpleNamespace

import numpy

from postprocess import parse_command_line
from regions import build_region_rule
from slow_directions import get_correlation_time, get_window
from walker_groups import find_groups


def make_chain(times, num_steps, rng, num_walkers=128):
    """
    Return a toy chain and the center of each of its walkers.

    Args:
        times(array):    The correlation time of each parameter in steps.

        num_steps(int):    The length of the chain.

        rng(numpy.random.Generator):    Draws the moves.

        num_walkers(int):    The number of walkers.

    Returns:
        (array, array):    The positions, shape (steps, walkers, parameters),
        and whether each walker is about the second center.
    """

    decay = numpy.exp(-1 / times)
    positions = rng.normal(size=(num_steps, num_walkers, times.size))
    for step in range(1, num_steps):
        positions[step] = (
            decay * positions[step - 1]
            + numpy.sqrt(1 - decay**2) * positions[step]
        )
    in_second = numpy.arange(num_walkers) >= num_walkers // 2
    positions[:, in_second, 0] += 30
    return positions @ rng.normal(size=(times.size,) * 2), in_second


def main():
    """Run the test."""

    rng = numpy.random.default_rng(0)
    config = parse_command_line(["1", "--thin", "1", "--burn-in", "0"])
    config.group_kmeans_restarts = 5
    times = numpy.array([10.0, 20.0, 40.0, 100.0])
    positions, in_second = make_chain(times, 4000, rng)

    measured = get_correlation_time(positions, 50)
    print(f"Correlation time {measured:.1f}, true {times.max():g}.")
    assert abs(measured / times.max() - 1) < 0.15

    window = get_window(positions, 1, lag=50)
    assert window == numpy.ceil(5 * measured)
    assert get_window(positions[:300], 1, num_times=10, lag=50) == 300
    assert get_window(positions[:80], 1, lag=50) == 80

    # With one center, the second only holds walkers before the window.
    offset = positions[:, in_second].mean((0, 1)) - positions[
        :, ~in_second
    ].mean((0, 1))
    for num_centers, early in ((2, positions), (1, positions.copy())):
        if num_centers == 1:
            early[-window:, in_second] -= offset
        grouping = find_groups(early[-window:], config)
        rule = build_region_rule(
            SimpleNamespace(positions=early),
            {
                "splits": grouping[2],
                "coarse_labels": grouping[1],
                "labels": grouping[0],
                "excursions": grouping[4],
            },
            config,
        )[0]
        print(
            f"{num_centers} centers in the window: large regions "
            f"{rule.large_regions}, small {rule.small_regions}."
        )
        assert len(rule.large_regions) == num_centers
        assert not rule.small_regions
        assert rule.labels.shape == positions.shape[:2]
        assert numpy.array_equal(rule.labels[-window:], grouping[0])
        if num_centers == 2:
            assert (rule.labels[:, in_second] == rule.labels[0, -1]).all()
            assert (rule.labels[:, ~in_second] == rule.labels[0, 0]).all()
            assert rule.labels[0, 0] != rule.labels[0, -1]
        else:
            assert (rule.labels == rule.large_regions[0]).all()
    print("PASS")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
