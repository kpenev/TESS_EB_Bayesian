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

from walker_mixing import scan_discards

_logger = logging.getLogger(__name__)

RegionSamples = namedtuple(
    "RegionSamples",
    [
        "in_group",
        "quantities",
        "discard",
        "weight",
        "log_z_errors",
        "pessimistic_weight",
    ],
    defaults=[None],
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

    pessimistic_weight(float or None):    For a small region whose local
        chain is unresolved, the largest weight it may have; it then counts
        at its worst in the budget: this weight replaces ``weight`` in its
        error terms, and its CDF error is max(F_r, 1 - F_r) at every quantile
        (TEC-142 comment of 2026-12-03 on unconverged local chains). None
        otherwise.
"""

QuantileBudget = namedtuple(
    "QuantileBudget",
    [
        "quantity",
        "level",
        "value",
        "error",
        "error_upper",
        "error_unlimited_draws",
        "error_unlimited",
        "variances",
        "chain_errors",
        "converged",
        "lower_variances",
    ],
    defaults=[None],
)
"""
The error budget of one quantile of the combined posterior.

Attributes:
    quantity(str), level(float):    The quantile.

    value(float):    x_q.

    error(float):    sigma_F with the lower bound of each e_r (the verdict).

    error_upper(float):    sigma_F with the upper bound of each e_r (for
        automatic extensions).

    error_unlimited_draws(float):    sigma_F with unlimited draws but the
        current local chains (upper bounds).

    error_unlimited(float):    sigma_F with unlimited draws and local-chain
        steps (upper bounds), i.e. what no automatic extension can reduce.

    variances(dict):    For each region, its contribution to sigma_F^2
        (upper bounds) in three parts: (``draw``, ``local``, ``fixed``),
        reduced by more draws, by more local-chain steps (small regions), and
        only by more main-chain sampling (large regions).

    chain_errors(dict):    For each region, (F_r(x_q), sigma_r, whether its
        indicator mixes, the steps discarded beyond the region's discard);
        see `get_region_error()`.

    converged(bool):    Whether ``error`` is within the limit.

    lower_variances(dict):    For each region, its contribution to sigma_F^2
        with the lower bound of its e_r, whose sum is ``error``^2 (the
        verdict).
"""


def get_combined_quantile(regions, name, level, discards):
    """
    Return x_q of one quantity: the weighted quantile of all regions' samples.

    Each sample of region r after its discard for this quantile (``discards``,
    by region) has weight w_r / n_r.
    """

    values = []
    weights = []
    for label, region in regions.items():
        discard = discards[label]
        kept = region.quantities[name][discard:][region.in_group[discard:]]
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


def get_region_error(region, name, value, first):
    """
    Return F_r at a value, its error, whether its indicator mixes and when.

    The indicator is tested (see `GroupSteps.test_mixing()`) after the
    discard ``first`` and, if it does not mix there, after later and later
    discards of the same scan (TEC-142 comment of 2026-12-02 on the discards);
    F_r and its error are from the steps after the first discard at which it
    mixes. A region entirely on one side after ``first`` has F_r 0 or 1
    exactly. If the indicator mixes after no discard, F_r is from the steps
    after ``first``, with the whole share on its minority side as its error,
    min(F_r, 1 - F_r): that mass might be anywhere from none to double what
    was sampled (TEC-142 comment of 2026-12-02 on unmixed indicators).

    Returns:
        (float, float, bool, int):    F_r, its error, whether the indicator
        mixes, and the (thinned) steps discarded: where it mixes, else
        ``first``.
    """

    below = region.quantities[name] <= value
    first_share = None
    for steps in scan_discards(region.in_group, first=first):
        share = numpy.mean(steps.get_values(below))
        if first_share is None:
            first_share = share
            if share in (0.0, 1.0):
                return share, 0.0, True, first
        mixing = steps.test_mixing(below, require_first_order=False)
        if mixing.mixed:
            return (
                share,
                min(max(share, 1 - share), mixing.fit.get_share_error()),
                True,
                steps.discard,
            )
    return first_share, min(first_share, 1 - first_share), False, first


def _find_quantile(regions, name, level):
    """
    Return x_q and each region's part, from the samples the budget keeps.

    x_q is computed from each region's samples after its discard for this
    quantile, starting with its own; a region whose indicator at x_q needs a
    later start gets that discard, and x_q is recomputed, until no discard
    changes (TEC-142 comment of 2026-12-02 on the quantiles). The discards only
    grow, so this ends.

    Returns:
        (float, dict):    x_q, and for each region F_r(x_q), its error,
        whether the indicator mixes, and the (thinned) steps discarded beyond
        the region's own discard.
    """

    discards = {label: region.discard for label, region in regions.items()}
    while True:
        value = get_combined_quantile(regions, name, level, discards)
        chain_errors = {
            label: get_region_error(region, name, value, discards[label])
            for label, region in regions.items()
        }
        later = {label: errors[3] for label, errors in chain_errors.items()}
        if later == discards:
            return value, {
                label: (*errors[:3], errors[3] - regions[label].discard)
                for label, errors in chain_errors.items()
            }
        discards = later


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

    return [
        _get_quantile_budget(regions, name, level, max_error, small_regions)
        for name in next(iter(regions.values())).quantities
        for level in levels
    ]


def _get_quantile_budget(regions, name, level, max_error, small_regions):
    """Return the `QuantileBudget` of one quantile, see `get_budget()`."""

    value, chain_errors = _find_quantile(regions, name, level)
    # A region whose local chain is unresolved counts at its worst.
    for label, region in regions.items():
        if region.pessimistic_weight is not None:
            share, _, _, later = chain_errors[label]
            chain_errors[label] = (share, max(share, 1 - share), False, later)
    lower_variances = {}
    variances = {}
    for label, region in regions.items():
        lower_variances[label], variances[label] = _get_region_variances(
            region, chain_errors[label][:2], level, label in small_regions
        )
    lower = sum(lower_variances.values())
    totals = numpy.sum(list(variances.values()), axis=0)
    return QuantileBudget(
        name,
        level,
        value,
        numpy.sqrt(lower),
        numpy.sqrt(totals.sum()),
        numpy.sqrt(totals[1] + totals[2]),
        numpy.sqrt(totals[2]),
        variances,
        chain_errors,
        bool(numpy.sqrt(lower) <= max_error),
        lower_variances,
    )


def _get_region_variances(region, chain_error, level, small):
    """
    Return a region's contribution to sigma_F^2 at a quantile.

    sigma_F^2 = sum_r w_r^2 (sigma_r^2 + (F_r - q)^2 e_r^2); with the upper
    bound of e_r, e_r^2 is the sum of its draw part D_r^2 and its sample part
    S_r^2.

    Args:
        region(RegionSamples):    The region.

        chain_error((float, float)):    F_r(x_q) and sigma_r.

        level(float):    q.

        small(bool):    Whether the region is sampled by a local chain, so
            that more local-chain steps reduce sigma_r and S_r.

    Returns:
        (float, (float, float, float)):    The contribution with the lower
        bound of e_r (the verdict), and with the upper bound in three parts
        (see `QuantileBudget.variances`): the draw part w_r^2 (F_r - q)^2
        D_r^2, and the rest w_r^2 (sigma_r^2 + (F_r - q)^2 S_r^2), as the
        local part of a small region or the fixed part of a large one.
    """

    weight = (
        region.weight
        if region.pessimistic_weight is None
        else region.pessimistic_weight
    )
    share, sigma = chain_error
    offset = share - level
    errors = region.log_z_errors
    rest = weight**2 * (sigma**2 + offset**2 * errors["samples_upper"] ** 2)
    return weight**2 * (sigma**2 + offset**2 * errors["lower"] ** 2), (
        weight**2 * offset**2 * errors["draws"] ** 2,
        rest if small else 0.0,
        0.0 if small else rest,
    )


def _describe_region_error(region, errors, thin):
    """Return how the log shows one region's part of a quantile's budget."""

    share, error, mixed, later = errors
    return (
        f"{region}: {share:.3f} +- {error:.4f}"
        + ("" if mixed else " (not converged)")
        + (f" ({later * thin} steps later)" if later else "")
    )


def log_budget(budget, tic_id, thin):
    """
    Log the error budget of every quantile, and the target's verdict.

    Args:
        budget([QuantileBudget]):    See `get_budget()`.

        tic_id(int):    The target.

        thin(int):    The thinning of the steps the discards count.
    """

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
                _describe_region_error(region, errors, thin)
                for region, errors in row.chain_errors.items()
            ),
        )
    for region in budget[0].chain_errors:
        _logger.info(
            "Region %s: the budget discarded up to %d steps beyond the "
            "discard the bridge used.",
            region,
            max(row.chain_errors[region][3] for row in budget) * thin,
        )
    _logger.info(
        "TIC %d has %sconverged.",
        tic_id,
        "" if all(row.converged for row in budget) else "not ",
    )
