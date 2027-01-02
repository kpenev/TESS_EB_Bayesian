"""
Stage C of TEC-142: a target's error budget and its automatic extensions.

Small regions get local chains only if the main chain is long or nearly
converged (see `weigh_large_regions()`). A target with a large region whose
bridge failed (too few useful draws whatever the number of components, see
`bridge_sampling.has_failed()`) goes to review at once, since its weights mean
nothing. Otherwise (TEC-142 comments of 2026-12-03 on the extensions), with
L = ``config.convergence_max_error`` and the upper error bounds,

1. if sigma_F with unlimited draws and local-chain steps exceeds
   ``config.extension_main_margin`` L at some quantile, the target needs more
   main-chain sampling, or a larger accepted error. So that the review can
   choose, the steps below are still done with L raised to the smallest limit
   that would pass here; then the target stops for review. But if it is at
   least ``config.local_chain_max_error_factor`` L, stop for review without
   extending anything;
2. while the bridge of a small region fails, extend its local chain by one run
   and re-bridge it: a longer chain has the distinct positions to fit more
   Gaussians, which a region of a complicated shape needs. Stop for review
   once every region whose bridge fails is at
   ``config.extension_max_local_steps`` (or its chain was declared converged);
3. while sigma_F with unlimited draws but the current local chains exceeds
   ``config.extension_local_margin`` L somewhere, extend by one run the local
   chain of the small region with the largest local-chain-reducible term at
   the worst quantile, then re-bridge it; a region at
   ``config.extension_max_local_steps`` is passed over for the others that
   need steps, and the target stops for review once none is left (see
   `_choose_local_region()`);
4. then, region by region, give the region with the largest draw term at the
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
            self._grouping[0], region, self._main_chain, self._config
        )

    def is_large(self, region):
        """Return whether the main chain samples a region."""

        return region in self._grouping[1].large_regions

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


def _may_extend(target, region, config):
    """
    Return whether a small region's local chain may get more steps.

    It may unless it was declared converged, or has
    ``config.extension_max_local_steps``.
    """

    return (
        target.is_extendable(region)
        and target.get_local_steps(region) < config.extension_max_local_steps
    )


def _choose_local_region(target, limit, config):
    """
    Return the small region whose local chain to extend next, and for what.

    The quantiles beyond the local-chain margin are tried worst first. At
    each, the region is the one with the largest local-chain term of those
    whose chain may still be extended (see `_may_extend()`). The others do not
    stop it from being extended, although the target cannot pass before they
    do: its weight is needed for the review. But a quantile that would be
    within the margin without their terms is skipped, since then only they
    need steps.

    Args:
        target(Target):    The target, bridged and with its budget.

        limit(float):    The largest acceptable sigma_F.

        config:    The command line configuration (``extension_local_margin``
            and ``extension_max_local_steps``).

    Returns:
        (int, QuantileBudget) or None:    The region and the quantile it is
        extended for, or None if no quantile needs a chain that may be
        extended.
    """

    limit *= config.extension_local_margin
    for row in sorted(
        target.budget, key=lambda row: row.error_unlimited_draws, reverse=True
    ):
        terms = {
            region: parts[1]
            for region, parts in row.variances.items()
            if parts[1] > 0
        }
        candidates = [
            region for region in terms if _may_extend(target, region, config)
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
        return "local chains declared converged"
    return f"local chain of region {max(capped, key=capped.get)} at its cap"


def _describe_failed_regions(target, failed, config):
    """Return which bridges failed, and with how many useful draws."""

    return "bridge failed: " + ", ".join(
        f"region {region} has "
        + " and ".join(
            f"{get_useful_draws(half):.1f}"
            for half, _ in target.masses[region].estimate.halves
        )
        + f" useful draws (needs {config.bridge_min_useful_draws:g})"
        for region in failed
    )


def _get_draw_batches(target, row, limit, config):
    """
    Return the region to give draws to at a quantile, and its new batches.

    The region with the largest draw term gets enough draws (the term falls
    as 1/N) to bring it, as a standard deviation, down to the larger of
    `_draw_term_fraction` times the next-largest region's and the level at
    which the quantile reaches sigma_F = ``limit``; with nothing to aim at, it
    would need unlimited draws. A request beyond
    ``config.extension_max_draws`` is cut to the cap if the term would then be
    below the next-largest region's (the turn passes on), and is returned as it
    is otherwise (TEC-142 comment of 2026-12-03 on the cap).
    """

    draws = sorted(
        ((parts[0], region) for region, parts in row.variances.items()),
        reverse=True,
    )
    largest, region = draws[0]
    next_largest = draws[1][0] if len(draws) > 1 else 0.0
    goal = max(
        _draw_term_fraction**2 * next_largest,
        limit**2 - (row.error_upper**2 - largest),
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


def _check_main_chain(target, config):
    """
    Return if a target needs more main-chain sampling, and what to aim for.

    Args:
        target(Target):    The target, bridged and with its budget.

        config:    The command line configuration (``convergence_max_error``,
            ``extension_main_margin`` and ``local_chain_max_error_factor``).

    Returns:
        (str or None, float or None):    What the review is for if more
        main-chain sampling is needed, and the largest sigma_F the extensions
        should reach: ``config.convergence_max_error``, or if that needs more
        main-chain sampling, the smallest limit that does not. None if that is
        so large that nothing should be extended.
    """

    limit = config.convergence_max_error
    worst = _worst(target.budget, "error_unlimited")
    if worst.error_unlimited <= config.extension_main_margin * limit:
        return None, limit
    return (
        f"main-chain sampling ({worst.quantity} {worst.level:g} quantile: "
        f"{worst.error_unlimited:.4f} with unlimited draws and local-chain "
        "steps)",
        (
            worst.error_unlimited / config.extension_main_margin
            if worst.error_unlimited
            < config.local_chain_max_error_factor * limit
            else None
        ),
    )


def _extend_once(target, failed, limit, config):
    """
    Extend a target's samples by one local-chain run or addition of draws.

    Args:
        target(Target):    The target, bridged and with its budget.

        failed([int]):    The regions whose bridge failed, all small.

        limit(float):    The largest sigma_F to reach.

        config:    The command line configuration.

    Returns:
        str or None:    Why nothing could be extended, None if it was.
    """

    if failed:
        extendable = [
            region for region in failed if _may_extend(target, region, config)
        ]
        if not extendable:
            return _describe_failed_regions(target, failed, config)
        _logger.info(
            "Extension: one more run of the local chain of region %d (%s).",
            extendable[0],
            _describe_failed_regions(target, extendable[:1], config),
        )
        target.extend_local_chain(extendable[0])
        return None
    worst = _worst(target.budget, "error_unlimited_draws")
    if worst.error_unlimited_draws > config.extension_local_margin * limit:
        choice = _choose_local_region(target, limit, config)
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
        return None
    worst = _worst(target.budget, "error_upper")
    region, batches = _get_draw_batches(target, worst, limit, config)
    if batches * config.bridge_draws > config.extension_max_draws:
        return f"draws of region {region} beyond the cap"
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
    return None


def extend_target(target, config):
    """
    Extend a target's samples until it converges or needs a review.

    A target that needs more main-chain sampling is still extended if its
    errors are not too large (see `_check_main_chain()`), so that its review
    can choose between that and accepting a larger error.

    Args:
        target(Target):    The target, bridged and with its budget.

        config:    The command line configuration (``convergence_max_error``,
            ``bridge_draws``, ``local_chain_max_error_factor`` and the
            ``extension_*`` options).

    Returns:
        str:    Why it stopped: "converged", or what the review is for.
    """

    while True:
        failed = target.get_failed_regions()
        if any(target.is_large(region) for region in failed):
            return "review: " + _describe_failed_regions(target, failed, config)
        if not failed and all(row.converged for row in target.budget):
            return "converged"
        review, limit = _check_main_chain(target, config)
        if limit is None:
            stuck = (
                _describe_failed_regions(target, failed, config)
                if failed
                else None
            )
        elif not failed and all(row.error <= limit for row in target.budget):
            stuck = None
        else:
            stuck = _extend_once(target, failed, limit, config)
            if stuck is None:
                continue
        return "review: " + "; ".join(filter(None, (review, stuck)))


def weigh_large_regions(main_chain, rule, convergence, config):
    """
    Set the small regions aside if the main chain needs sampling first.

    More main-chain sampling changes the regions, so local chains are only
    worth their time if the main chain is long, or so close to converged that
    the review may accept it: with at least
    ``config.local_chain_min_main_steps`` steps, or with all errors that only
    more main-chain sampling can reduce below
    ``config.local_chain_max_error_factor`` times
    ``config.convergence_max_error``, from the large regions alone (TEC-164
    design comment, step 6).

    Args:
        main_chain(MainChain):    The main chain.

        rule(RegionRule):    Assigns points to regions; if the local chains
            have to wait, its small regions move to its
            ``unweighed_regions``.

        convergence((dict, dict)):    What `group_convergence.test_groups()`
            returned for the large regions.

        config:    The command line configuration.

    Returns:
        Target or None:    The target with only its large regions, or None if
        there are small regions to run local chains for.
    """

    small_regions = rule.small_regions
    if (
        small_regions
        and main_chain.backend.iteration >= config.local_chain_min_main_steps
    ):
        return None
    rule.unweighed_regions = small_regions
    target = Target(main_chain, (rule.labels, rule), (*convergence, {}), config)
    if not small_regions:
        return target
    worst = _worst(target.budget, "error_unlimited")
    max_error = (
        config.local_chain_max_error_factor * config.convergence_max_error
    )
    wait = worst.error_unlimited >= max_error
    _logger.info(
        "TIC %d: local chains of small regions %s %s: the main chain has %d "
        "steps (enough: %d), and its largest error is %.4f, at the %s %g "
        "quantile (limit %g).",
        config.tic_id,
        small_regions,
        "wait for more main-chain sampling" if wait else "run",
        main_chain.backend.iteration,
        config.local_chain_min_main_steps,
        worst.error_unlimited,
        worst.quantity,
        worst.level,
        max_error,
    )
    if wait:
        return target
    rule.unweighed_regions = []
    return None


def finish_target(target, rule, config):
    """
    Extend a target's regions as needed, and log the budget.

    Args:
        target(Target):    The target, bridged and with its budget.

        rule(RegionRule):    Its rule assigning points to regions.

        config:    The command line configuration.

    Returns:
        str:    Why the extensions stopped (see `extend_target()`), with the
        small regions left without weights.

    Raises:
        RuntimeError:    If the target converged without the weights of some
            small regions.
    """

    reason = extend_target(target, config)
    if rule.unweighed_regions:
        if reason == "converged":
            raise RuntimeError(
                f"TIC {config.tic_id} converged although its small regions "
                f"{rule.unweighed_regions} have no weights."
            )
        reason += "; no local chains yet for small regions " + ", ".join(
            str(region) for region in rule.unweighed_regions
        )
    log_budget(target.budget, config.tic_id, config.thin)
    _logger.info("TIC %d: %s.", config.tic_id, reason)
    return reason
