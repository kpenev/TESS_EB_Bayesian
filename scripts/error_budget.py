"""
The error budget of the combined posterior's quantiles (TEC-142 stage C).

The combined posterior is F(x) = sum_r w_r F_r(x) over the regions, w_r from
the bridge and F_r each region's own CDF. At the overall quantile x_q
(F(x_q) = q) of each quantity and level q, its error is

    sigma_F^2 = sum_r w_r^2 sigma_r^2 + sum_r w_r^2 (F_r - q)^2 e_r^2

with sigma_r the error of F_r(x_q) from the region's chain (main chain after
the group's discard, or a small region's local chain after its discard), and
e_r the error of log Z_r from the bridge. The design is in the TEC-142
comment of 2026-12-01 on stage C.
"""

from collections import namedtuple
import logging

import numpy

from walker_mixing import GroupSteps

_logger = logging.getLogger(__name__)

RegionSamples = namedtuple(
    "RegionSamples",
    ["in_group", "quantities", "discard", "weight", "log_z_errors"],
)
"""
What the error budget needs of one region.

Attributes:
    in_group(array):    Whether each position of the region's chain is in the
        region, shape (steps, walkers).

    quantities(dict):    The value of each quantity at each position of that
        chain (see `group_convergence.get_quantities()`).

    discard(int):    The steps of that chain to discard at the start.

    weight(float):    The region's weight from the bridge.

    log_z_errors(dict):    The error of the region's log evidence:
        ``lower`` and ``upper`` (see `bridge_sampling.cross_fit_log_evidence`),
        and the parts ``draws``, ``samples_lower`` and ``samples_upper`` (see
        `postprocess_results.get_error_parts()`); all 0 for a single region.
"""

QuantileBudget = namedtuple(
    "QuantileBudget",
    [
        "quantity",
        "level",
        "value",
        "error",
        "error_upper",
        "error_unlimited",
        "chain_errors",
        "converged",
    ],
)
"""
The error budget of one quantile of the combined posterior.

Attributes:
    quantity(str), level(float):    The quantile.

    value(float):    x_q.

    error(float):    sigma_F with the lower bound of each e_r (the verdict).

    error_upper(float):    sigma_F with the upper bound of each e_r (for
        automatic extensions).

    error_unlimited(float):    sigma_F with unlimited draws and local-chain
        steps (upper bounds), i.e. what no automatic extension can reduce.

    chain_errors(dict):    For each region, (F_r(x_q), sigma_r, whether its
        indicator mixes).

    converged(bool):    Whether ``error`` is within the limit.
"""


def get_combined_quantile(regions, name, level):
    """
    Return x_q of one quantity: the weighted quantile of all regions' samples.

    Each sample of region r after its discard has weight w_r / n_r.
    """

    values = []
    weights = []
    for region in regions.values():
        kept = region.quantities[name][region.discard :][
            region.in_group[region.discard :]
        ]
        values.append(kept)
        weights.append(numpy.full(kept.size, region.weight / kept.size))
    values = numpy.concatenate(values)
    weights = numpy.concatenate(weights)
    order = numpy.argsort(values)
    cumulative = numpy.cumsum(weights[order])
    return values[order][
        min(
            numpy.searchsorted(cumulative, level * cumulative[-1]),
            values.size - 1,
        )
    ]


def get_region_error(region, name, value):
    """
    Return F_r at a value, its error and whether its indicator mixes.

    A region entirely on one side has F_r 0 or 1 exactly. One whose indicator
    does not mix after its discard (see `GroupSteps.test_mixing()`) counts
    with the largest possible error, max(F_r, 1 - F_r).
    """

    steps = GroupSteps(region.in_group, region.discard)
    below = region.quantities[name] <= value
    share = numpy.mean(steps.get_values(below))
    if share in (0.0, 1.0):
        return share, 0.0, True
    mixing = steps.test_mixing(below, require_first_order=False)
    worst = max(share, 1 - share)
    if not mixing.mixed:
        return share, worst, False
    return share, min(worst, mixing.fit.get_share_error()), True


def get_budget(regions, levels, max_error, small_regions=()):
    """
    Return the error budget of every quantile of every quantity.

    Args:
        regions(dict):    The `RegionSamples` of each region.

        levels([float]):    The levels q of the quantiles.

        max_error(float):    The largest acceptable sigma_F.

        small_regions:    The regions sampled by local chains: their own
            errors vanish with unlimited local-chain steps.

    Returns:
        [QuantileBudget]:    One per quantity and level.
    """

    budget = []
    for name in next(iter(regions.values())).quantities:
        for level in levels:
            value = get_combined_quantile(regions, name, level)
            chain_errors = {
                label: get_region_error(region, name, value)
                for label, region in regions.items()
            }
            # Per region: weight, F_r - q, sigma_r, and e_r (lower, upper and
            # with unlimited draws and local-chain steps).
            terms = [
                (
                    region.weight,
                    chain_errors[label][0] - level,
                    chain_errors[label][1],
                    region.log_z_errors["lower"],
                    region.log_z_errors["upper"],
                    region.log_z_errors["samples_upper"],
                    label in small_regions,
                )
                for label, region in regions.items()
            ]
            error = get_combined_error(
                (weight, offset, sigma, lower)
                for weight, offset, sigma, lower, _, _, _ in terms
            )
            budget.append(
                QuantileBudget(
                    name,
                    level,
                    value,
                    error,
                    get_combined_error(
                        (weight, offset, sigma, upper)
                        for weight, offset, sigma, _, upper, _, _ in terms
                    ),
                    get_combined_error(
                        (
                            weight,
                            offset,
                            0.0 if small else sigma,
                            0.0 if small else samples,
                        )
                        for weight, offset, sigma, _, _, samples, small in terms
                    ),
                    chain_errors,
                    bool(error <= max_error),
                )
            )
    return budget


def log_budget(budget, tic_id):
    """Log the error budget of every quantile, and the target's verdict."""

    for row in budget:
        _logger.info(
            "%s, %g quantile %.6g: error %.4f of the combined CDF (%.4f with "
            "the upper bounds of the regions' log evidences, %.4f with "
            "unlimited draws and local-chain steps); regions' CDF there and "
            "its error: %s.",
            row.quantity,
            row.level,
            row.value,
            row.error,
            row.error_upper,
            row.error_unlimited,
            ", ".join(
                f"{region}: {share:.3f} +- {error:.4f}"
                + ("" if mixed else " (not converged)")
                for region, (share, error, mixed) in row.chain_errors.items()
            ),
        )
    _logger.info(
        "TIC %d has %sconverged.",
        tic_id,
        "" if all(row.converged for row in budget) else "not ",
    )


def get_combined_error(terms):
    """
    Return sigma_F from each region's (weight, F_r - q, sigma_r, e_r).

    sigma_F^2 = sum_r w_r^2 (sigma_r^2 + (F_r - q)^2 e_r^2).
    """

    return numpy.sqrt(
        sum(
            weight**2 * (sigma**2 + offset**2 * log_z_error**2)
            for weight, offset, sigma, log_z_error in terms
        )
    )
