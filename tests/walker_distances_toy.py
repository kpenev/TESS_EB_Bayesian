#!/usr/bin/env python3

"""
Test which walkers `walker_distances.get_walker_distances()` links.

Each check draws walkers of simulated Gaussian groups in 21 dimensions whose
positions are correlated from step to step, and asks in how many linked sets
they end up (single linkage, limit 1.5 as in postprocess.py):

    1. stuck walkers in two places 40 widths apart: never linked;
    2. a stuck walker inside a well sampled group: linked to it;
    3. slow walkers of one group: a single set;
    4. two groups 10 times narrower than the large one next to them, 40 of
       their widths apart: two sets.

Run with PYTHONPATH=scripts.
"""

import sys

import numpy
from scipy.sparse.csgraph import connected_components

from walker_distances import get_walker_distances

_num_parameters = 21
_min_positions = 210
_large_group = numpy.eye(_num_parameters)


def _get_walker(rng, num_steps, correlation, center=0.0, widths=1.0):
    """Return one walker's positions, displaced in the first parameter."""

    offsets = rng.standard_normal((num_steps, _num_parameters))
    for step in range(1, num_steps):
        offsets[step] = (
            correlation * offsets[step - 1]
            + numpy.sqrt(1.0 - correlation**2) * offsets[step]
        )
    offsets *= widths
    offsets[:, 0] += center
    return offsets


def _get_sets(walkers, rng):
    """Return the linked set of each walker."""

    distances = get_walker_distances(
        walkers, rng, 200, _large_group, _min_positions
    )
    return connected_components(distances <= 1.5, directed=False)[1]


def _check_stuck_apart(rng):
    """Check 1."""

    sets = _get_sets(
        [
            _get_walker(rng, num_steps, 0.0, center, 0.2)
            for center in (0.0, 40.0)
            for num_steps in (1, 3, 10)
        ],
        rng,
    )
    return not set(sets[:3]) & set(sets[3:]), f"sets {sets.tolist()}"


def _check_stuck_inside(rng):
    """Check 2."""

    walkers = [_get_walker(rng, 1000, 0.9) for _ in range(5)]
    walkers.extend(
        _get_walker(rng, num_steps, 0.0, widths=0.2) for num_steps in (1, 3, 30)
    )
    sets = _get_sets(walkers, rng)
    return sets.max() == 0, f"sets {sets.tolist()}"


def _check_slow(rng):
    """Check 3."""

    numbers = [
        int(
            _get_sets(
                [_get_walker(rng, num_steps, 0.98) for _ in range(num_walkers)],
                rng,
            ).max()
            + 1
        )
        for num_walkers in (12, 40)
        for num_steps in (_min_positions, 1000)
    ]
    return numbers == [1] * 4, f"number of sets {numbers}"


def _check_narrow(rng):
    """Check 4."""

    widths = numpy.ones(_num_parameters)
    widths[:3] = 0.1
    sets = _get_sets(
        [
            _get_walker(rng, 300, 0.9, center, widths)
            for center in (0.0, 4.0)
            for _ in range(6)
        ],
        rng,
    )
    return sets.tolist() == [0] * 6 + [1] * 6, f"sets {sets.tolist()}"


def main():
    """Avoid polluting the global namespace."""

    rng = numpy.random.default_rng(0)
    passed = []
    for check in (
        _check_stuck_apart,
        _check_stuck_inside,
        _check_slow,
        _check_narrow,
    ):
        success, details = check(rng)
        passed.append(success)
        print(
            f"{'PASS' if success else 'FAIL'}: "
            f"{check.__name__.removeprefix('_check_')}: {details}",
            flush=True,
        )
    sys.exit(0 if all(passed) else 1)


if __name__ == "__main__":
    main()
