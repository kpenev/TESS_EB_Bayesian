"""
Why toy A's transient settings are biased: fitted burn-in against the truth.

For the AR(1) walkers of `error_budget_toy_a.py` started at +3 (sd 0.1), the
share of walkers below a value c at step t is exact:
Phi((c - mu_t) / s_t), mu_t = 3 rho^t, s_t^2 = 0.01 rho^(2t) + 1 - rho^(2t).
For each indicator of the per-group test this prints the fitted thinning,
the fitted move probabilities, the burn-in they imply, the exact time the
share needs to come within 1e-3 of its stationary value (the tolerance of
`TwoStateFit.get_burn_in()`), the fitted and true indicator correlation at
the thinning, and the share's remaining bias at the accepted discard.

Run with the pipeline's scripts on the path:

    PYTHONPATH=scripts python3 tests/error_budget_toy_a_burn_in.py
"""

from argparse import ArgumentParser

import numpy
from scipy.stats import multivariate_normal, norm

from error_budget_toy_a import _levels, _rho, _simulate, _tau
from group_convergence import test_group


def _exact_share(value, step):
    """Return the exact share of walkers below a value at a step."""

    decay = _rho**step
    return norm.cdf(
        (value - 3.0 * decay) / numpy.sqrt(0.01 * decay**2 + 1 - decay**2)
    )


def _exact_burn_in(value, tolerance=1e-3):
    """Return the first step the share is within tolerance of stationary."""

    step = 0
    while abs(_exact_share(value, step) - norm.cdf(value)) > tolerance:
        step += 1
    return step


def _indicator_correlation(value, lag):
    """Return the exact lag correlation of the indicator below a value."""

    share = norm.cdf(value)
    joint = multivariate_normal(
        mean=[0.0, 0.0], cov=[[1.0, _rho**lag], [_rho**lag, 1.0]]
    ).cdf([value, value])
    return (joint - share**2) / (share * (1 - share))


def main():
    """Print the comparison for a few repeats of one setting."""

    parser = ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--per-tau", type=float, default=5)
    parser.add_argument("--walkers", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    config = parser.parse_args()
    steps = int(config.per_tau * _tau)
    for repeat in range(config.repeats):
        quantities = _simulate(
            steps, config.walkers, True, numpy.random.default_rng(repeat)
        )
        convergence = test_group(
            numpy.ones((steps, config.walkers), dtype=bool),
            quantities,
            _levels,
        )
        print(f"repeat {repeat}: discard {convergence.discard} steps")
        for test in convergence.tests:
            fit = test.mixing.fit
            fitted = 1 - fit.move_probabilities.sum()
            bias = _exact_share(test.value, convergence.discard) - norm.cdf(
                test.value
            )
            print(
                f"    {test.quantity} q={test.level}: thinning {fit.thin}, "
                f"first-order {fit.first_order}, fitted burn-in "
                f"{fit.get_burn_in():.0f}, exact {_exact_burn_in(test.value)}; "
                f"lag-{fit.thin} correlation fitted {fitted:.3f}, exact "
                f"{_indicator_correlation(test.value, fit.thin):.3f}; share "
                f"bias at the discard {bias:+.4f}"
            )


if __name__ == "__main__":
    main()
