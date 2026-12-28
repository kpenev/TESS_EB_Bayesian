"""
Test step 1a's mixing check on walkers that cross a density dip freely.

The first parameter's posterior is a mixture of two unit Gaussians at -2.5
and +2.5, deep enough a dip for 1a to try a split there; the other
parameters are independent AR(1) Gaussians. Walkers move through the mixture
by a random-walk Metropolis, so they cross the dip along continuous paths.
No split between the modes should be kept when walkers cross freely, whatever
the weights, and it should be in the control, where each walker stays in the
mode it started in (TEC-142, the one untested case of the 2026-11-30 mixing
check).

With the default options, a split may be ruled out because there is no gap,
before the mixing check. So the freely crossing walkers are also tried with a
loose limit on the crossing ratio, 0.5: then splits must reach the mixing check.

Run with the pipeline's scripts on the path:

    PYTHONPATH=scripts python3 tests/mixing_check_toy.py
"""

from argparse import ArgumentParser, Namespace
import sys

import numpy
from scipy.stats import norm

from postprocess import parse_command_line
from walker_groups import find_groups

_centre = 2.5
_num_parameters = 4
_rho = 0.95
_loose_limit = 0.5


def _log_mode_density(values, weights):
    """Return the log of the first parameter's mixture density."""

    return numpy.logaddexp(
        numpy.log(weights[0]) + norm.logpdf(values, -_centre, 1.0),
        numpy.log(weights[1]) + norm.logpdf(values, _centre, 1.0),
    )


def _simulate(weights, frozen, shape, rng):
    """
    Return the walkers' positions and log-probabilities.

    Args:
        weights((float, float)):    The weights of the two modes.

        frozen(bool):    Whether each walker stays in its starting mode.

        shape((int, int)):    Steps and walkers.

        rng(numpy.random.Generator):    The random numbers.

    Returns:
        (array, array):    Positions, shape (steps, walkers, parameters), and
        log-probabilities, shape (steps, walkers).
    """

    steps, walkers = shape
    modes = numpy.where(rng.random(walkers) < weights[0], -_centre, _centre)
    first = numpy.empty(shape)
    first[0] = modes + rng.standard_normal(walkers)
    for step in range(1, steps):
        if frozen:
            first[step] = (
                modes
                + _rho * (first[step - 1] - modes)
                + numpy.sqrt(1 - _rho**2) * rng.standard_normal(walkers)
            )
            continue
        proposal = first[step - 1] + rng.standard_normal(walkers)
        accept = numpy.log(rng.random(walkers)) < _log_mode_density(
            proposal, weights
        ) - _log_mode_density(first[step - 1], weights)
        first[step] = numpy.where(accept, proposal, first[step - 1])
    # Independent, so each mode is isotropic: the hard case for 2-means when
    # 1a tries to split a mode further (no direction is clearly best).
    others = numpy.empty((steps, walkers, _num_parameters - 1))
    others[0] = rng.standard_normal(others.shape[1:])
    for step in range(1, steps):
        others[step] = _rho * others[step - 1] + numpy.sqrt(
            1 - _rho**2
        ) * rng.standard_normal(others.shape[1:])
    positions = numpy.concatenate([first[:, :, None], others], axis=2)
    return positions, _log_mode_density(first, weights) + norm.logpdf(
        others
    ).sum(axis=2)


def _run(label, weights, frozen, options, config):
    """Run one scenario and return whether it behaved as expected."""

    positions = _simulate(
        weights,
        frozen,
        (options.steps, options.walkers),
        numpy.random.default_rng(options.seed),
    )[0]
    sides = positions[:, :, 0] > 0
    crossings = (sides[1:] != sides[:-1]).sum(axis=0)
    coarse_labels, splits = find_groups(positions, config)[1:3]
    kept = [split for split in splits if split["kept"]]
    # Whether a kept split separates the modes: its labels agree with the
    # side of the dip for almost every position.
    separated = any(
        max(
            numpy.mean((coarse_labels == split["new_group"]) == sides),
            numpy.mean((coarse_labels == split["new_group"]) != sides),
        )
        > 0.99
        for split in kept
    )
    outcome = "split along the dip kept" if separated else "no split kept"
    passed = separated == frozen
    if not splits and config.group_max_crossing_ratio == _loose_limit:
        outcome, passed = "inconclusive: no split was tested", False
    print(
        f"{'PASS' if passed else 'FAIL'} {label}: {outcome}; {len(splits)} "
        f"splits tested, {len(kept)} kept; crossings per walker median "
        f"{numpy.median(crossings):.0f}, walkers never crossing "
        f"{numpy.mean(crossings == 0):.2f}"
    )
    sys.stdout.flush()
    return passed


def main():
    """Run the scenarios."""

    parser = ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--walkers", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--scenarios",
        type=int,
        nargs="+",
        default=range(5),
        help="Only these (from 0), e.g. to run them side by side.",
    )
    options = parser.parse_args()
    # The pipeline's options, at their defaults (the TIC and burn-in are
    # required but unused).
    sys.argv = [sys.argv[0], "0", "--burn-in", "0"]
    config = parse_command_line()
    loose = Namespace(
        **{**vars(config), "group_max_crossing_ratio": _loose_limit}
    )
    scenarios = [
        ("mixing, equal weights", (0.5, 0.5), False, config),
        ("mixing, weights 0.3 and 0.7", (0.3, 0.7), False, config),
        ("mixing, equal weights, loose limit", (0.5, 0.5), False, loose),
        ("mixing, weights 0.3 and 0.7, loose limit", (0.3, 0.7), False, loose),
        (
            "control: frozen walkers, weights 0.3 and 0.7",
            (0.3, 0.7),
            True,
            config,
        ),
    ]
    results = [
        _run(*scenarios[index][:3], options, scenarios[index][3])
        for index in options.scenarios
    ]
    print(f"{sum(results)} of {len(results)} scenarios passed.")


if __name__ == "__main__":
    main()
