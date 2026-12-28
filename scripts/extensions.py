"""
Stage C of TEC-142: a target's error budget and its automatic extensions.

A target with a region whose bridge failed (too few useful draws whatever the
number of components, see `bridge_sampling.has_failed()`) goes to review at
once, since its weights mean nothing. Otherwise (TEC-142 comments of
2026-12-03 on the extensions), with L = ``config.convergence_max_error`` and
the upper error bounds,

1. if sigma_F with unlimited draws and local-chain steps exceeds
   ``config.extension_main_margin`` L at some quantile, only more main-chain
   sampling can help: stop for review without extending anything;
2. while sigma_F with unlimited draws but the current local chains exceeds
   ``config.extension_local_margin`` L somewhere, extend by one run the local
   chain of the small region with the largest local-chain-reducible term at
   the worst quantile, then re-bridge it; a region at
   ``config.extension_max_local_steps`` is passed over for the others that
   need steps, and the target stops for review once none is left (see
   `_choose_local_region()`);
3. then, region by region, give the region with the largest draw term at the
   worst quantile enough draws to bring that term, as a standard deviation,
   down to the larger of half the next-largest region's draw term and the
   level at which the quantile passes (stop for review beyond
   ``config.extension_max_draws`` per half);

until sigma_F <= L at every quantile (with the lower bounds, the verdict).
"""

import logging
from math import ceil

import numpy

from bridge_sampling import get_useful_draws, has_failed
from error_budget import RegionSamples, get_budget, log_budget
from local_chain import (
    get_backend,
    get_group_input,
    get_local_chain_samples,
    get_local_chain_state,
    run_small_region,
)
from postprocess_results import get_log_z_errors
from region_masses import (
    RegionMass,
    combine_estimates,
    cross_fit_regions,
    get_bridge_samples,
)

_logger = logging.getLogger(__name__)

# A region's draw term is brought down to this fraction of the next-largest
# region's (as standard deviations), so the regions take turns.
_draw_term_fraction = 0.5


def get_pessimistic_weight(mass, group_input, config):
    """
    Return the largest weight a small region may have, if its chain is open.

    TEC-142 comment of 2026-12-03 on unconverged local chains: the weight's
    log raised by 3 times its upper error plus
    ``config.unconverged_log_margin``, at most 1; or 1 if the local chain's
    log-probability quantiles have not converged (it may still be climbing
    toward the region's bulk).

    Args:
        mass(RegionMass):    The region's mass.

        group_input(dict):    Where its local chain is (see
            `local_chain.get_group_input()`).

        config:    The command line configuration.

    Returns:
        float or None:    The pessimistic weight, or None if the local chain
        is converged or declared converged.
    """

    verdict, reliable = get_local_chain_state(group_input)
    if verdict != "unresolved":
        return None
    if not reliable:
        return 1.0
    return min(
        1.0,
        mass.weight
        * numpy.exp(
            3 * mass.log_weight_error_upper + config.unconverged_log_margin
        ),
    )


class Target:
    """A target's regions, their masses and their error budget."""

    def __init__(self, main_chain, grouping, convergence, config):
        """
        Bridge every region and compute the error budget.

        Args:
            main_chain(MainChain):    The main chain.

            grouping((array, RegionRule)):    The group of each main-chain
                position, and the rule assigning points to regions.

            convergence((dict, dict, dict)):    The `GroupConvergence` of
                each large region and the main chain's quantities (see
                `group_convergence.test_groups()`), and the bridge samples of
                each small region (see `local_chain.resolve_small_groups()`).

            config:    The command line configuration.
        """

        self._main_chain = main_chain
        self._config = config
        # The group of each main-chain position, and the region rule.
        self._grouping = grouping
        # The convergence of each large region, and the main chain's
        # quantities.
        self._large = convergence[:2]
        samples, chain_fractions = get_bridge_samples(
            main_chain,
            grouping[1],
            (
                grouping[0],
                {
                    region: test.discard
                    for region, test in convergence[0].items()
                },
            ),
            convergence[2],
        )
        # Each region's bridge samples, chain fraction and batches of draws.
        self._bridge = {
            "samples": samples,
            "chain_fractions": chain_fractions,
            "batches": dict.fromkeys(samples, 1),
        }
        if len(samples) == 1:
            (region,) = samples
            _logger.info("Region %d is the only one: weight 1.", region)
            self.masses = {
                region: RegionMass(None, 1.0, 0.0, 0.0, chain_fractions[region])
            }
        else:
            self.masses = combine_estimates(
                cross_fit_regions(main_chain, grouping[1], samples, config),
                chain_fractions,
            )
        self.budget = self._get_budget()

    def get_draw_batches(self, region):
        """Return how many batches of draws per half a region has."""

        return self._bridge["batches"][region]

    def _group_input(self, region):
        """Return where a small region's local chain is."""

        return get_group_input(
            self._grouping[0] == region,
            self._main_chain.positions,
            self._main_chain.log_prob,
            self._config,
        )

    def get_failed_regions(self):
        """Return the regions whose bridge failed (see `has_failed()`)."""

        return [
            region
            for region, mass in self.masses.items()
            if has_failed(mass.estimate, self._config)
        ]

    def get_local_steps(self, region):
        """Return the number of steps of a small region's local chain."""

        return get_backend(self._group_input(region), read_only=True).iteration

    def is_extendable(self, region):
        """Return whether a small region's local chain may be extended."""

        return (
            get_local_chain_state(self._group_input(region))[0]
            != "declared converged"
        )

    def _get_budget(self):
        """Return the error budget with the current masses and chains."""

        labels, rule = self._grouping
        groups, quantities = self._large
        regions = {
            region: RegionSamples(
                labels == region,
                quantities,
                groups[region].discard,
                self.masses[region].weight,
                get_log_z_errors(self.masses[region].estimate),
            )
            for region in rule.large_regions
        }
        for region in rule.small_regions:
            group_input = self._group_input(region)
            regions[region] = RegionSamples(
                *get_local_chain_samples(group_input),
                self.masses[region].weight,
                get_log_z_errors(self.masses[region].estimate),
                get_pessimistic_weight(
                    self.masses[region], group_input, self._config
                ),
            )
        return get_budget(
            regions,
            self._config.convergence_quantiles,
            self._config.convergence_max_error,
            rule.small_regions,
        )

    def _rebridge(self, region):
        """Bridge one region again, and recompute the weights and budget."""

        estimates = {
            label: mass.estimate for label, mass in self.masses.items()
        }
        estimates.update(
            cross_fit_regions(
                self._main_chain,
                self._grouping[1],
                {region: self._bridge["samples"][region]},
                self._config,
                {region: self._bridge["batches"][region]},
            )
        )
        self.masses = combine_estimates(
            estimates, self._bridge["chain_fractions"]
        )
        self.budget = self._get_budget()

    def extend_local_chain(self, region):
        """Add one run of steps to a small region's local chain."""

        self._bridge["samples"][region] = run_small_region(
            self._main_chain, self._grouping, region, self._config, extend=True
        )[1]
        self._rebridge(region)

    def add_draws(self, region, batches):
        """Bring a region's draws up to a number of batches per half."""

        self._bridge["batches"][region] = batches
        self._rebridge(region)


def _worst(budget, column):
    """Return the budget row with the largest value of a column."""

    return max(budget, key=lambda row: getattr(row, column))


def _choose_local_region(target, config):
    """
    Return the small region whose local chain to extend next, and for what.

    The quantiles beyond the local-chain margin are tried worst first. At
    each, the region is the one with the largest local-chain term of those
    whose chain may still be extended: neither declared converged nor at
    ``config.extension_max_local_steps``. The other regions do not stop it
    from being extended, although the target cannot pass before they do: its
    weight is needed for the review. But a quantile that would be within the
    margin without their terms is skipped, since then only they need steps.

    Args:
        target(Target):    The target, bridged and with its budget.

        config:    The command line configuration (``convergence_max_error``,
            ``extension_local_margin`` and ``extension_max_local_steps``).

    Returns:
        (int, QuantileBudget) or None:    The region and the quantile it is
        extended for, or None if no quantile needs a chain that may be
        extended.
    """

    limit = config.extension_local_margin * config.convergence_max_error
    for row in sorted(
        target.budget, key=lambda row: row.error_unlimited_draws, reverse=True
    ):
        terms = {
            region: parts[1]
            for region, parts in row.variances.items()
            if parts[1] > 0
        }
        candidates = [
            region
            for region in terms
            if target.is_extendable(region)
            and target.get_local_steps(region)
            < config.extension_max_local_steps
        ]
        stuck = sum(
            term for region, term in terms.items() if region not in candidates
        )
        if candidates and row.error_unlimited_draws**2 - stuck > limit**2:
            return max(candidates, key=terms.get), row
    return None


def _describe_stuck_region(target, row, config):
    """
    Return what the review is for when no local chain is left to extend.

    That is the region at ``config.extension_max_local_steps`` with the
    largest local-chain term at a quantile, or if none is, that the chains
    were declared converged.
    """

    capped = {
        region: parts[1]
        for region, parts in row.variances.items()
        if parts[1] > 0
        and target.is_extendable(region)
        and target.get_local_steps(region) >= config.extension_max_local_steps
    }
    if not capped:
        return "review: local chains declared converged"
    return (
        f"review: local chain of region {max(capped, key=capped.get)} at its "
        "cap"
    )


def _describe_failed_regions(target, failed, config):
    """Return what the review is for when the bridges of regions failed."""

    return "review: bridge failed: " + ", ".join(
        f"region {region} has "
        + " and ".join(
            f"{get_useful_draws(half):.1f}"
            for half, _ in target.masses[region].estimate.halves
        )
        + f" useful draws (needs {config.bridge_min_useful_draws:g})"
        for region in failed
    )


def _get_draw_batches(target, row, config):
    """
    Return the region to give draws to at a quantile, and its new batches.

    The region with the largest draw term gets enough draws (the term falls
    as 1/N) to bring it, as a standard deviation, down to the larger of
    `_draw_term_fraction` times the next-largest region's and the level at
    which the quantile reaches sigma_F = L; with nothing to aim at, it would
    need unlimited draws. A request beyond ``config.extension_max_draws`` is
    cut to the cap if the term would then be below the next-largest region's
    (the turn passes on), and is returned as it is otherwise (TEC-142 comment
    of 2026-12-03 on the cap).
    """

    draws = sorted(
        ((parts[0], region) for region, parts in row.variances.items()),
        reverse=True,
    )
    largest, region = draws[0]
    next_largest = draws[1][0] if len(draws) > 1 else 0.0
    goal = max(
        _draw_term_fraction**2 * next_largest,
        config.convergence_max_error**2 - (row.error_upper**2 - largest),
    )
    batches = target.get_draw_batches(region)
    cap = config.extension_max_draws // config.bridge_draws
    request = (
        max(batches + 1, ceil(batches * largest / goal))
        if goal > 0
        else numpy.inf
    )
    if request > cap > batches and largest * batches / cap < next_largest:
        return region, cap
    return region, request


def extend_target(target, config):
    """
    Extend a target's samples until it converges or needs a review.

    Args:
        target(Target):    The target, bridged and with its budget.

        config:    The command line configuration (``convergence_max_error``,
            ``bridge_draws`` and the ``extension_*`` options).

    Returns:
        str:    Why it stopped: "converged", or what the review is for.
    """

    limit = config.convergence_max_error
    while True:
        failed = target.get_failed_regions()
        if failed:
            return _describe_failed_regions(target, failed, config)
        if all(row.converged for row in target.budget):
            return "converged"
        worst = _worst(target.budget, "error_unlimited")
        if worst.error_unlimited > config.extension_main_margin * limit:
            return (
                f"review: main-chain sampling ({worst.quantity} "
                f"{worst.level:g} quantile: {worst.error_unlimited:.4f} with "
                "unlimited draws and local-chain steps)"
            )
        worst = _worst(target.budget, "error_unlimited_draws")
        if worst.error_unlimited_draws > config.extension_local_margin * limit:
            choice = _choose_local_region(target, config)
            if choice is None:
                return _describe_stuck_region(target, worst, config)
            region, worst = choice
            _logger.info(
                "Extension: one more run of the local chain of region %d "
                "(%s %g quantile, %.4f with unlimited draws).",
                region,
                worst.quantity,
                worst.level,
                worst.error_unlimited_draws,
            )
            target.extend_local_chain(region)
            continue
        worst = _worst(target.budget, "error_upper")
        region, batches = _get_draw_batches(target, worst, config)
        if batches * config.bridge_draws > config.extension_max_draws:
            return f"review: draws of region {region} beyond the cap"
        _logger.info(
            "Extension: region %d to %d batches of draws (%s %g quantile, "
            "%.4f with the upper error bounds).",
            region,
            batches,
            worst.quantity,
            worst.level,
            worst.error_upper,
        )
        target.add_draws(region, batches)


def finish_target(main_chain, grouping, convergence, config):
    """
    Bridge a target's regions, extend them as needed, and log the budget.

    Args:
        main_chain, grouping, convergence, config:    See `Target`.

    Returns:
        (Target, str):    The target, with its final masses and budget, and
        why the extensions stopped (see `extend_target()`).
    """

    target = Target(main_chain, grouping, convergence, config)
    reason = extend_target(target, config)
    log_budget(target.budget, config.tic_id, config.thin)
    _logger.info("TIC %d: %s.", config.tic_id, reason)
    return target, reason
