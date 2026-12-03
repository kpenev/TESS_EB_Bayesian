"""
Toy A of the error budget validation (TEC-142 comment of 2026-12-03).

Walkers are independent AR(1) processes with a standard normal stationary
distribution, so the true CDF is exact. Each repeat finds the group's discard
with the per-group test (as the pipeline does), computes the error budget, and
records z = (F_true(x_q) - q) / sigma_F for each quantity and level, with
``require_first_order`` False (as the budget does now) and True. If sigma_F
is the right size, z scatters with standard deviation 1.

Run with the pipeline's scripts on the path:

    PYTHONPATH=scripts python3 tests/error_budget_toy_a.py [--repeats N]
"""

from argparse import ArgumentParser
from contextlib import contextmanager
import multiprocessing
import sys

import numpy
from scipy.stats import norm

import walker_mixing
from error_budget import RegionSamples, get_budget
from group_convergence import test_group

_levels = [0.1, 0.5, 0.9]
_num_quantities = 3
# The autocorrelation time of each walker, in steps.
_tau = 50.0
_rho = (_tau - 1) / (_tau + 1)
_zero_errors = dict.fromkeys(
    ["lower", "upper", "draws", "samples_lower", "samples_upper"], 0.0
)


@contextmanager
def _first_order_required(required):
    """Make `GroupSteps.test_mixing()` use the given require_first_order."""

    original = walker_mixing.GroupSteps.test_mixing

    def patched(self, indicator, require_first_order, max_drift=3.0):
        del require_first_order
        return original(self, indicator, required, max_drift)

    walker_mixing.GroupSteps.test_mixing = patched
    try:
        yield
    finally:
        walker_mixing.GroupSteps.test_mixing = original


def _simulate(steps, walkers, transient, rng):
    """Return AR(1) walkers, shape (steps, walkers), for each quantity."""

    quantities = {}
    for index in range(_num_quantities):
        values = numpy.empty((steps, walkers))
        values[0] = (
            3.0 + 0.1 * rng.standard_normal(walkers)
            if transient
            else rng.standard_normal(walkers)
        )
        noise = numpy.sqrt(1 - _rho**2) * rng.standard_normal((steps, walkers))
        for step in range(1, steps):
            values[step] = _rho * values[step - 1] + noise[step]
        quantities[f"x{index}"] = values
    return quantities


def _run_repeat(arguments):
    """Return the discard, and z and fit details of each quantile."""

    setting, seed = arguments
    steps = int(setting["per_tau"] * _tau)
    quantities = _simulate(
        steps,
        setting["walkers"],
        setting["transient"],
        numpy.random.default_rng(seed),
    )
    in_group = numpy.ones((steps, setting["walkers"]), dtype=bool)
    region = RegionSamples(
        in_group,
        quantities,
        test_group(in_group, quantities, _levels).discard,
        1.0,
        _zero_errors,
    )
    result = {"discard": region.discard}
    for required in (False, True):
        with _first_order_required(required):
            result[required] = _get_rows(
                get_budget({0: region}, _levels, 0.01), region
            )
    return result


def _get_rows(budget, region):
    """
    Return each quantile's z and fit details from a one-region budget.

    One row per quantile: z, whether its indicator mixes, whether its fit is
    first-order, and whether it needed a later start than the region.
    """

    rows = []
    for row in budget:
        mixed, later = row.chain_errors[0][2:]
        fit = walker_mixing.GroupSteps(
            region.in_group, region.discard + later
        ).get_fit(region.quantities[row.quantity] <= row.value)
        rows.append(
            (
                (norm.cdf(row.value) - row.level) / row.error,
                mixed,
                fit.first_order,
                later > 0,
            )
        )
    return numpy.array(rows, dtype=float)


def _describe(rows):
    """Return the statistics of z and of the fits for one choice."""

    z, mixed, first_order, later = rows.T
    first = first_order > 0

    def spread(selected):
        return z[selected].std() if selected.any() else numpy.nan

    return (
        f"std(z) {z.std():.2f}, mean z {z.mean():+.2f} +- "
        f"{z.std() / numpy.sqrt(z.size):.2f}, max |z| "
        f"{numpy.abs(z).max():.1f}; unmixed {1 - mixed.mean():.2f}, not "
        f"first-order {1 - first.mean():.2f}, later start {later.mean():.2f};"
        f" std(z) first-order {spread(first):.2f}, not {spread(~first):.2f}"
    )


def _summarize(setting, results):
    """Print the statistics of one setting."""

    discards = [result["discard"] for result in results]
    print(
        f"{setting['per_tau']:>3} tau per walker, {setting['walkers']:>3} "
        f"walkers{', transient' if setting['transient'] else ''}: median "
        f"discard {numpy.median(discards):.0f} steps"
    )
    for required in (False, True):
        print(
            f"    require_first_order={required!s:5}: "
            + _describe(
                numpy.concatenate([result[required] for result in results])
            )
        )
    sys.stdout.flush()


def main():
    """Run every setting."""

    parser = ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run only the first and last settings.",
    )
    config = parser.parse_args()
    settings = [
        {"per_tau": per_tau, "walkers": walkers, "transient": transient}
        for per_tau in (5, 20, 100)
        for walkers in (64, 256)
        for transient in (False, True)
    ]
    if config.smoke:
        settings = settings[:1] + settings[-1:]
    with multiprocessing.get_context("fork").Pool(config.processes) as pool:
        for number, setting in enumerate(settings):
            _summarize(
                setting,
                pool.map(
                    _run_repeat,
                    [
                        (setting, [number, repeat])
                        for repeat in range(config.repeats)
                    ],
                ),
            )


if __name__ == "__main__":
    main()
