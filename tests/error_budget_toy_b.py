"""
Toy B of the error budget validation (TEC-142 comments of 2026-12-03).

The posterior is a mixture of two modes, each a product of independent
Student-t distributions: weight 0.3 with scale 1 centred at -c along the
first parameter, and weight 0.7 with scale 1.5 centred at +c. Heavy tails make
the bridge's Gaussian-mixture reference densities fit poorly, as for real
posteriors, so its weights have realistic errors at the pipeline's number of
draws. The two regions are the two sides of the first parameter's zero, and
their true weights follow exactly from the t CDFs. Each region is sampled by
its own AR(1) walkers (on a Gaussian scale, mapped to t marginals), so the
chains carry no information about the weights; those come from the real
cross-fitted bridge on the mixture's log-density. The walkers of a region
sample its whole mode, while the bridge assumes samples of the posterior
restricted to the region: the mass of either mode across zero (reported) must
stay well below the bridge's errors.

Each repeat records z = (F_true(x_q) - q) / sigma_F at the quantiles of the
first three parameters, with the lower (verdict) and upper error bounds, the
pull of the bridged weight of the first region, and the bridge's errors.

Run with the pipeline's scripts on the path:

    PYTHONPATH=scripts python3 tests/error_budget_toy_b.py [--repeats N]
"""

from argparse import ArgumentParser
from functools import partial
import multiprocessing
from os import path, remove
import sys
from tempfile import mkdtemp

import numpy
from scipy.stats import norm, t as student

from bridge_sampling import cross_fit_log_evidence
from error_budget import RegionSamples, get_budget
from group_convergence import test_group
from postprocess import parse_command_line
from postprocess_results import RegionDraws, get_log_z_errors
from region_masses import combine_estimates

_levels = [0.1, 0.5, 0.9]
_num_quantities = 3
_weights = (0.3, 0.7)
_scales = (1.0, 1.5)
_tau = 50.0
_rho = (_tau - 1) / (_tau + 1)


class _Mixture:
    """The toy posterior: two modes of independent Student-t parameters."""

    def __init__(self, options):
        """Set the degrees of freedom, centres and number of parameters."""

        self.dof = options.dof
        self.centres = (-options.centre, options.centre)
        self.num_parameters = options.parameters

    def _locations(self, mode):
        """Return the location of a mode in each parameter."""

        locations = numpy.zeros(self.num_parameters)
        locations[0] = self.centres[mode]
        return locations

    def log_density(self, points):
        """Return the log-density at points (one per row)."""

        return numpy.logaddexp(
            *(
                numpy.log(weight)
                + student.logpdf(
                    points, self.dof, self._locations(mode), scale
                ).sum(axis=1)
                for mode, (weight, scale) in enumerate(zip(_weights, _scales))
            )
        )

    def evaluate_in_region(self, draws, region):
        """Return the log-density at draws, -inf outside the region."""

        log_prob = numpy.full(draws.shape[0], -numpy.inf)
        inside = (draws[:, 0] < 0) == (region == 0)
        log_prob[inside] = self.log_density(draws[inside])
        return log_prob

    def cdf(self, parameter, value):
        """Return the exact CDF of one parameter at a value."""

        return sum(
            weight
            * student.cdf(
                value,
                self.dof,
                self.centres[mode] if parameter == 0 else 0.0,
                scale,
            )
            for mode, (weight, scale) in enumerate(zip(_weights, _scales))
        )

    def get_true_weight(self, region):
        """Return a region's exact share of the posterior."""

        below = self.cdf(0, 0.0)
        return below if region == 0 else 1 - below

    def get_wrong_side_mass(self):
        """Return the larger share of either mode on the other side of 0."""

        return max(
            student.sf(self.centres[1] / _scales[1], self.dof),
            student.sf(-self.centres[0] / _scales[0], self.dof),
        )

    def simulate(self, region, steps, walkers, rng):
        """
        Return AR(1) walkers sampling one region's mode.

        The positions have shape (steps, walkers, parameters).
        """

        latent = numpy.empty((steps, walkers, self.num_parameters))
        latent[0] = rng.standard_normal(latent.shape[1:])
        noise = numpy.sqrt(1 - _rho**2) * rng.standard_normal(latent.shape)
        for step in range(1, steps):
            latent[step] = _rho * latent[step - 1] + noise[step]
        return self._locations(region) + _scales[region] * student.ppf(
            norm.cdf(latent), self.dof
        )


def _sample_region(mixture, region, setting, rng):
    """Return a region's chain: its bridge samples and its budget samples."""

    positions = mixture.simulate(
        region, int(setting["per_tau"] * _tau), setting["walkers"], rng
    )
    in_group = numpy.ones(positions.shape[:2], dtype=bool)
    quantities = {
        f"x{index}": positions[:, :, index] for index in range(_num_quantities)
    }
    discard = test_group(in_group, quantities, _levels).discard
    kept = positions[discard:].reshape(-1, positions.shape[2])
    samples = {
        "positions": kept,
        "log_prob": mixture.log_density(kept),
        "walkers": numpy.broadcast_to(
            numpy.arange(positions.shape[1]),
            (positions.shape[0] - discard, positions.shape[1]),
        ).flatten(),
        "steps": numpy.repeat(
            numpy.arange(positions.shape[0] - discard), positions.shape[1]
        ),
    }
    return samples, (in_group, quantities, discard)


def _run_repeat(arguments):
    """Return z per quantile, the weight's pull and the bridge's errors."""

    mixture, setting, seed, config = arguments
    rng = numpy.random.default_rng(seed)
    chains = [
        _sample_region(mixture, region, setting, rng) for region in (0, 1)
    ]
    fname = path.join(mkdtemp(), "draws.h5")
    try:
        estimates = {
            region: cross_fit_log_evidence(
                chains[region][0],
                partial(mixture.evaluate_in_region, region=region),
                RegionDraws(fname, region, seed[-1], num_batches=1),
                config,
            )
            for region in (0, 1)
        }
    finally:
        if path.exists(fname):
            remove(fname)
    masses = combine_estimates(estimates, {0: 0.5, 1: 0.5})
    budget = get_budget(
        {
            region: RegionSamples(
                *chains[region][1],
                masses[region].weight,
                get_log_z_errors(masses[region].estimate),
            )
            for region in (0, 1)
        },
        _levels,
        0.01,
    )
    offsets = [
        mixture.cdf(int(row.quantity[1:]), row.value) - row.level
        for row in budget
    ]
    rows = numpy.array(
        [
            (
                int(row.quantity[1:]),
                row.level,
                offset / row.error,
                offset / row.error_upper,
            )
            for row, offset in zip(budget, offsets)
        ]
    )
    return (
        rows,
        numpy.log(masses[0].weight / mixture.get_true_weight(0))
        / masses[0].log_weight_error_lower,
        [estimates[region].error_lower for region in (0, 1)],
    )


def _summarize(results):
    """Print the statistics by quantity, of the weights and of the bridge."""

    rows = numpy.concatenate([result[0] for result in results])
    for index in range(_num_quantities):
        for level in _levels:
            selected = (rows[:, 0] == index) & (rows[:, 1] == level)
            lower, upper = rows[selected, 2], rows[selected, 3]
            print(
                f"x{index} q={level}: z (lower bounds) std {lower.std():.2f}, "
                f"mean {lower.mean():+.2f} +- "
                f"{lower.std() / numpy.sqrt(lower.size):.2f}, max |z| "
                f"{numpy.abs(lower).max():.1f}; z (upper bounds) std "
                f"{upper.std():.2f}"
            )
    lower, upper = rows[:, 2], rows[:, 3]
    pulls = numpy.array([result[1] for result in results])
    errors = numpy.array([result[2] for result in results])
    print(
        f"all: z (lower) std {lower.std():.2f}, mean {lower.mean():+.2f}, "
        f"max |z| {numpy.abs(lower).max():.1f}; z (upper) std "
        f"{upper.std():.2f}; weight pull (lower bound) std {pulls.std():.2f},"
        f" mean {pulls.mean():+.2f}; median log Z error (lower bound) "
        f"{numpy.median(errors[:, 0]):.4f}, {numpy.median(errors[:, 1]):.4f}"
    )
    sys.stdout.flush()


def main():
    """Run the repeats."""

    parser = ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--per-tau", type=float, default=20)
    parser.add_argument("--walkers", type=int, default=64)
    # Tuned so the bridge's log Z error at the pipeline's 5000 draws is about
    # 0.03, as for real targets, with less than 3e-4 of either mode across
    # zero (TEC-142 comment of 2026-12-03 on toy B's redesign).
    parser.add_argument("--dof", type=float, default=2.5)
    parser.add_argument(
        "--centre",
        type=float,
        default=36.7,
        help="Each mode's distance from zero along the first parameter.",
    )
    parser.add_argument("--parameters", type=int, default=21)
    options = parser.parse_args()
    mixture = _Mixture(options)
    print(
        f"{options.parameters} parameters, {options.dof:g} degrees of "
        f"freedom, modes at +-{options.centre:g}: true weights "
        f"{mixture.get_true_weight(0):.6f}, {mixture.get_true_weight(1):.6f};"
        f" wrong-side mass {mixture.get_wrong_side_mass():.1e}"
    )
    # The pipeline's bridge options, at their defaults (the TIC and burn-in
    # are required but unused).
    sys.argv = [sys.argv[0], "0", "--burn-in", "0"]
    config = parse_command_line()
    setting = {"per_tau": options.per_tau, "walkers": options.walkers}
    with multiprocessing.get_context("fork").Pool(options.processes) as pool:
        _summarize(
            pool.map(
                _run_repeat,
                [
                    (mixture, setting, [7, repeat], config)
                    for repeat in range(options.repeats)
                ],
            )
        )


if __name__ == "__main__":
    main()
