#!/usr/bin/env python3
"""
Validate how step 1a finds the gaps between groups of walkers (TEC-164).

Toys with criteria fixed beforehand: 5 parameters and 2000 steps, walkers as
independent AR(1) processes with Gaussian stationary distributions. A wide mode
W (240 walkers, mean 0, sd (3, 1, 1, 1, 1)) and a narrow mode N (16 walkers,
mean (15, 0, 0, 0, 0), sd 0.5); no walker changes mode. `_bisect()` with the
post-processing defaults, seed 0. Mislabelled positions are those on the other
mode's side of a split.

1.  W and N: the first split mislabels at most 250 positions.
2.  Replay: `in_second_half()` on 20000 random positions reproduces its labels.
3.  One mode (256 walkers, N(0, I)): no split.
4.  The same for one mode that mixes slowly (AR(1) correlation 0.999 instead
    of 0.9, so about half the window to forget a position).
5.  N next to W, with W mixing slowly (0.999): criterion 1.
6.  One mode (256 walkers, sd (3, 1, 1, 1, 1)) whose walkers try only 1 in 20
    moves where the first parameter is above 2, so are slow on that side: no
    split.
7.  A walker that never moves, at N's mean, next to W: criterion 1. With
    another nearby, at (16, 1, 0, 0, 0), a split has both on one side and
    mislabels at most 250 positions: nothing moves between them, so their side
    has no typical density.
8.  W, N and a walker that never moves at (25, 0, 0, 0, 0): a split has only
    that walker on one side, and another mislabels at most 250 positions of W.
9.  Two parallel ridges in the plane of two parameters (216 and 40 walkers, sd
    10 along and 0.5 across them, 6 apart), which overlap in every parameter:
    criterion 1.
10. Two modes (216 and 40 walkers) apart only along (1, 1, 1, 0, 0), by 12,
    with sd 1 along it and 4 across it in the first three parameters. No plane
    of two parameters separates them cleanly, so the boundary has to be turned:
    along the best line in one, the midpoint mislabels at least 500 positions;
    the first split at most 250.

Run with the pipeline's scripts on the path (about 5 minutes):

    PYTHONPATH=scripts python3 tests/split_boundary_toy.py [CHECK ...]

with the names of some of the checks (see `main()`) to run only those.
"""

import sys
from types import SimpleNamespace

import numpy

from split_boundary import in_second_half
from walker_groups import _bisect

num_steps = 2000
max_mislabelled = 250
narrow_mean = (15.0, 0.0, 0.0, 0.0, 0.0)
near_position = (16.0, 1.0, 0.0, 0.0, 0.0)
far_position = (25.0, 0.0, 0.0, 0.0, 0.0)
# The post-processing default of the 1a option.
CONFIG = SimpleNamespace(group_max_dip=0.05, num_parallel=4)


def simulate(rng, means, sds, num_walkers, correlation=0.9):
    """
    Return the positions of walkers moving as independent AR(1) processes.

    Each starts from the stationary distribution, a Gaussian with the given
    means and standard deviations per parameter.

    Returns:
        array:    Shape (steps, walkers, parameters).
    """

    means = numpy.asarray(means, dtype=float)
    noise = rng.standard_normal((num_steps, num_walkers, means.size))
    deviations = numpy.empty_like(noise)
    deviations[0] = noise[0]
    for step in range(1, num_steps):
        deviations[step] = (
            correlation * deviations[step - 1]
            + numpy.sqrt(1.0 - correlation**2) * noise[step]
        )
    return means + numpy.asarray(sds, dtype=float) * deviations


def simulate_slow_side(rng, num_walkers, slow_above=2.0, slowdown=20.0):
    """
    Return positions of one mode with walkers that are slow on one side.

    Metropolis moves in a Gaussian with standard deviations (3, 1, 1, 1, 1).
    A move is tried with the lower of the probabilities at its two ends, 1 or
    1 / ``slowdown`` if the first parameter is above ``slow_above``, so the
    stationary distribution stays the Gaussian.

    Returns:
        array:    Shape (steps, walkers, parameters).
    """

    sds = numpy.array([3.0, 1.0, 1.0, 1.0, 1.0])
    positions = numpy.empty((num_steps, num_walkers, sds.size))
    positions[0] = sds * rng.standard_normal((num_walkers, sds.size))
    for step in range(1, num_steps):
        old = positions[step - 1]
        new = old + 0.8 * sds * rng.standard_normal(old.shape)
        log_ratio = 0.5 * ((old / sds) ** 2 - (new / sds) ** 2).sum(axis=1)
        slow = numpy.maximum(old[:, 0], new[:, 0]) > slow_above
        accept = rng.random(num_walkers) < numpy.exp(
            numpy.minimum(log_ratio, 0.0)
        ) * numpy.where(slow, 1.0 / slowdown, 1.0)
        positions[step] = numpy.where(accept[:, None], new, old)
    return positions


def report(name, passed, detail):
    """Print one criterion's outcome and return whether it passed."""

    print(f"{'PASS' if passed else 'FAIL'}: {name}: {detail}")
    return passed


def count_mislabelled(in_second, in_narrow):
    """Return the positions on the other mode's side of a split."""

    narrow_side = in_second if in_second[in_narrow].mean() > 0.5 else ~in_second
    return int((narrow_side != in_narrow).sum())


def bisect(positions):
    """Return the splits of all positions and the lowest dip."""

    return _bisect(
        positions,
        numpy.ones(positions.shape[:2], dtype=bool),
        numpy.random.default_rng(0),
        CONFIG,
    )


def check_first_split(name, positions, num_first):
    """
    Check that the first split separates two modes.

    Args:
        name(str):    The criterion.

        positions(array):    Shape (steps, walkers, parameters).

        num_first(int):    The number of walkers in the first mode; the others
            are in the second.

    Returns:
        (bool, dict or None):    Whether it passed, and the split.
    """

    splits, lowest_dip = bisect(positions)
    if not splits:
        return report(name, False, f"no split, lowest dip {lowest_dip}"), None
    mislabelled = count_mislabelled(
        splits[0]["in_second"], get_second_mode(positions, num_first)
    )
    return (
        report(
            name,
            mislabelled <= max_mislabelled,
            f"{mislabelled} positions mislabelled (limit {max_mislabelled}), "
            f"dip {splits[0]['dip']:.2g}, found from {splits[0]['source']}",
        ),
        splits[0],
    )


def get_second_mode(positions, num_first):
    """Return which positions are of walkers after the first ``num_first``."""

    in_second = numpy.zeros(positions.shape[:2], dtype=bool)
    in_second[:, num_first:] = True
    return in_second


def check_no_split(name, positions):
    """Check that one mode has no gap; return the outcome."""

    splits, lowest_dip = bisect(positions)
    return report(name, not splits, f"lowest dip {lowest_dip:.2g}")


def simulate_modes(wide_correlation=0.9, frozen=()):
    """
    Return the positions of the modes W and N and of walkers that never move.

    Args:
        wide_correlation(float):    The AR(1) correlation of W's walkers.

        frozen([tuple]):    Where each walker that never moves is.

    Returns:
        array:    Shape (steps, walkers, parameters), walkers in this order.
    """

    rng = numpy.random.default_rng(0)
    wide_sds = (3.0, 1.0, 1.0, 1.0, 1.0)
    return numpy.concatenate(
        [
            simulate(rng, numpy.zeros(5), wide_sds, 240, wide_correlation),
            simulate(rng, narrow_mean, numpy.full(5, 0.5), 16),
        ]
        + [numpy.tile(place, (num_steps, 1, 1)) for place in frozen],
        axis=1,
    )


def check_two_modes():
    """Check criteria 1 and 2; return their outcomes."""

    positions = simulate_modes()
    passed, split = check_first_split("1. two modes", positions, 240)
    if split is None:
        return [passed]
    chosen = numpy.random.default_rng(1).choice(
        split["in_second"].size, 20000, replace=False
    )
    replayed = in_second_half(
        split["classifier"], positions.reshape(-1, 5)[chosen]
    )
    changed = int((replayed != split["in_second"].ravel()[chosen]).sum())
    return [
        passed,
        report(
            "2. replay",
            changed == 0,
            f"{changed} of {chosen.size} positions replayed differently",
        ),
    ]


def check_one_mode():
    """Check criteria 3 and 4; return their outcomes."""

    return [
        check_no_split(
            name,
            simulate(
                numpy.random.default_rng(2),
                numpy.zeros(5),
                numpy.ones(5),
                256,
                correlation,
            ),
        )
        for name, correlation in (
            ("3. one mode", 0.9),
            ("4. one slowly mixing mode", 0.999),
        )
    ]


def check_slow_wide_mode():
    """Check criterion 5; return its outcome."""

    return [
        check_first_split(
            "5. N next to a slowly mixing W", simulate_modes(0.999), 240
        )[0]
    ]


def check_slow_side():
    """Check criterion 6; return its outcome."""

    return [
        check_no_split(
            "6. one mode, slow on one side",
            simulate_slow_side(numpy.random.default_rng(3), 256),
        )
    ]


def check_frozen_walkers():
    """Check criterion 7; return its outcomes."""

    one, two = (
        numpy.delete(simulate_modes(frozen=frozen), slice(240, 256), axis=1)
        for frozen in ([narrow_mean], [narrow_mean, near_position])
    )
    mislabelled = [
        count_mislabelled(split["in_second"], get_second_mode(two, 240))
        for split in bisect(two)[0]
    ]
    return [
        check_first_split("7. a walker that never moves", one, 240)[0],
        report(
            "7. two walkers that never move",
            min(mislabelled, default=numpy.inf) <= max_mislabelled,
            f"positions mislabelled by each split {mislabelled}",
        ),
    ]


def check_two_gaps():
    """Check criterion 8; return its outcome."""

    positions = simulate_modes(frozen=[far_position])
    splits = bisect(positions)[0]
    mislabelled = [
        [
            count_mislabelled(
                split["in_second"], get_second_mode(positions, num_first)
            )
            for split in splits
        ]
        for num_first in (240, 256)
    ]
    # The far walker may be on either side of the split of W from N.
    allowed = max_mislabelled + num_steps
    return [
        report(
            "8. both gaps",
            0 in mislabelled[1]
            and min(mislabelled[0], default=allowed + 1) <= allowed,
            "positions mislabelled by each split: between W and the others "
            f"{mislabelled[0]}, between the far walker and the others "
            f"{mislabelled[1]}",
        )
    ]


def simulate_rotated(axes, sds, distance):
    """
    Return two modes (216 and 40 walkers) apart along the first of some axes.

    Args:
        axes(array):    Orthonormal axes, one per row.

        sds([float]):    The standard deviation of both modes along each.

        distance(float):    The distance between their means.

    Returns:
        array:    Shape (steps, walkers, parameters).
    """

    rng = numpy.random.default_rng(6)
    offset = numpy.zeros(len(sds))
    offset[0] = distance
    return (
        numpy.concatenate(
            [
                simulate(rng, numpy.zeros(len(sds)), sds, 216),
                simulate(rng, offset, sds, 40),
            ],
            axis=1,
        )
        @ axes
    )


def check_ridges():
    """Check criterion 9; return its outcome."""

    axes = numpy.eye(5)
    axes[:2, :2] = numpy.array([[1.0, -1.0], [1.0, 1.0]]) / numpy.sqrt(2.0)
    positions = simulate_rotated(axes, (0.5, 10.0, 1.0, 1.0, 1.0), 6.0)
    return [check_first_split("9. two parallel ridges", positions, 216)[0]]


def check_turned():
    """Check criterion 10; return its outcomes."""

    axes = numpy.eye(5)
    axes[:3, :3] = [
        numpy.array([1.0, 1.0, 1.0]) / numpy.sqrt(3.0),
        numpy.array([1.0, -1.0, 0.0]) / numpy.sqrt(2.0),
        numpy.array([1.0, 1.0, -2.0]) / numpy.sqrt(6.0),
    ]
    positions = simulate_rotated(axes, (1.0, 4.0, 4.0, 1.0, 1.0), 12.0)
    in_second = get_second_mode(positions, 216)
    # By symmetry, the best line in a plane of two of the three parameters.
    offsets = positions[..., :2].sum(axis=-1)
    midpoint = 0.5 * (offsets[in_second].mean() + offsets[~in_second].mean())
    in_plane = count_mislabelled(offsets > midpoint, in_second)
    return [
        report(
            "10. no plane of two parameters separates them",
            in_plane >= 500,
            f"{in_plane} positions mislabelled at the midpoint",
        ),
        check_first_split("10. turned boundary", positions, 216)[0],
    ]


def main():
    """Run the checks; exit with 1 if any fails."""

    checks = {
        "two_modes": check_two_modes,
        "one_mode": check_one_mode,
        "slow_wide_mode": check_slow_wide_mode,
        "slow_side": check_slow_side,
        "frozen_walkers": check_frozen_walkers,
        "two_gaps": check_two_gaps,
        "ridges": check_ridges,
        "turned": check_turned,
    }
    results = []
    for name in sys.argv[1:] or checks:
        results.extend(checks[name]())
        sys.stdout.flush()
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
