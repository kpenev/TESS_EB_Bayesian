"""
Drop the small groups that cannot matter (step 5 of the TEC-164 design).

Each small group's weight has an upper limit, from its best log-probability in
the main chain and the volume of the group it was cut from:

    ln(limit) = best ln p + 1/2 ln det(2 pi C)

with C the covariance of that group before the cut. If that group was itself
small, the last large one it was cut from counts instead: a few stuck walkers
cut from each other say nothing about the volume around them. Small groups are
dropped in the order of their limits, smallest first, as long as the sum of the
limits stays below ``--convergence-max-error`` times the weight of the heaviest
large group (its log evidence minus 3 times its error). A failed bridge gives
no weight; if those of all large groups failed, nothing is dropped.

This is decided once, before any local chain starts, and stored in the
post-processing file, so that a rerun, whose weights rest on more draws, does
not decide otherwise. The dropped groups' limits do not enter the error
budget.
"""

import logging

import h5py
import numpy

from bridge_sampling import has_failed
from region_masses import cross_fit_regions, get_bridge_samples
from walker_groups import get_volumes_before_cuts

_logger = logging.getLogger(__name__)

# The post-processing file's group holding the decision.
_decision_group = "negligible_groups"
# A large group's log evidence is lowered by this many times its error.
_num_errors = 3.0


def choose_negligible(log_limits, log_reference, max_fraction):
    """
    Return the small groups to drop.

    Args:
        log_limits(dict):    The log of each small group's upper limit.

        log_reference(float):    The log of the weight they are compared to,
            in the same units.

        max_fraction(float):    The sum of the dropped groups' limits stays
            below this times that weight.

    Returns:
        ([int], float):    The groups dropped, smallest limit first, and the
        sum of their limits over the weight.
    """

    dropped = []
    total = 0.0
    for group in sorted(log_limits, key=log_limits.get):
        # A limit far above the reference would overflow.
        fraction = numpy.exp(min(log_limits[group] - log_reference, 700.0))
        if total + fraction >= max_fraction:
            break
        total += float(fraction)
        dropped.append(group)
    return dropped, total


def _get_log_limits(main_chain, rule, grouping, config):
    """
    Return the log of the upper limit of each small region's weight.

    Args:
        main_chain(MainChain):    The main chain.

        rule(RegionRule):    Its small regions and labels.

        grouping((array, array, [dict])):    See
            `walker_groups.get_volumes_before_cuts()`.

        config:    The command line configuration
            (``group_min_large_walkers``).

    Returns:
        dict:    The log limit by region, in the units of the log evidences.
    """

    volumes = get_volumes_before_cuts(
        main_chain.positions[-grouping[0].shape[0] :],
        grouping,
        config.group_min_large_walkers,
    )
    return {
        region: float(
            main_chain.log_prob[rule.labels == region].max() + volumes[region]
        )
        for region in rule.small_regions
    }


def _get_log_reference(main_chain, rule, discards, config):
    """
    Return the log weight of the heaviest large region, lowered by its error.

    Args:
        main_chain(MainChain):    The main chain.

        rule(RegionRule):    Its large regions and labels.

        discards(dict):    The start discard of each large region.

        config:    The command line configuration.

    Returns:
        float or None:    Its log evidence minus 3 times the upper bound of
        its error, or None if the bridges of all large regions failed.
    """

    estimates = cross_fit_regions(
        main_chain,
        rule,
        get_bridge_samples(main_chain, rule, (rule.labels, discards), {})[0],
        config,
    )
    for region, estimate in estimates.items():
        if has_failed(estimate, config):
            _logger.warning(
                "TIC %d: the bridge of large region %d has too few useful "
                "draws: its weight is not used to drop small regions.",
                config.tic_id,
                region,
            )
    usable = [
        estimate
        for estimate in estimates.values()
        if not has_failed(estimate, config)
    ]
    if not usable:
        return None
    heaviest = max(usable, key=lambda estimate: estimate.log_evidence)
    return heaviest.log_evidence - _num_errors * heaviest.error_upper


def _load_decision(fname, max_fraction):
    """Return the stored (dropped regions, sum), None if there is none."""

    with h5py.File(fname, "a") as output:
        if _decision_group not in output:
            return None
        decision = output[_decision_group].attrs
        if decision["max_fraction"] != max_fraction:
            return None
        return (
            numpy.asarray(decision["dropped"], dtype=int).tolist(),
            float(decision["limit_sum"]),
        )


def _save_decision(fname, decision, log_limits, log_reference, max_fraction):
    """Store which regions were dropped and why, replacing any earlier one."""

    with h5py.File(fname, "a") as output:
        if _decision_group in output:
            del output[_decision_group]
        attributes = output.create_group(_decision_group).attrs
        attributes["regions"] = numpy.array(sorted(log_limits), dtype=int)
        attributes["log_limits"] = numpy.array(
            [log_limits[region] for region in sorted(log_limits)]
        )
        attributes["log_reference"] = (
            numpy.nan if log_reference is None else log_reference
        )
        attributes["dropped"] = numpy.array(decision[0], dtype=int)
        attributes["limit_sum"] = decision[1]
        attributes["max_fraction"] = max_fraction


def drop_negligible(main_chain, rule, grouping, discards, config):
    """
    Drop the small regions that cannot matter from the region rule.

    They keep their part of the parameter space, which then counts for no
    region, so the boundaries of the others, with which the large regions were
    just bridged, do not change.

    Args:
        main_chain(MainChain):    The main chain.

        rule(RegionRule):    Assigns points to regions; the regions dropped
            are no longer among its ``small_regions``, and the sum of their
            limits is its ``dropped_limit``.

        grouping((array, array, [dict])):    See
            `walker_groups.get_volumes_before_cuts()`.

        discards(dict):    The start discard of each large region in
            (thinned) steps (see `group_convergence.test_groups()`).

        config:    The command line configuration
            (``convergence_max_error`` and the options of
            `region_masses.cross_fit_regions()`).
    """

    if not rule.small_regions:
        return
    fname = config.postprocess_fname_pattern.format(tic_id=config.tic_id)
    max_fraction = config.convergence_max_error
    decision = _load_decision(fname, max_fraction)
    if decision is None:
        log_limits = _get_log_limits(main_chain, rule, grouping, config)
        log_reference = _get_log_reference(main_chain, rule, discards, config)
        decision = (
            ([], 0.0)
            if log_reference is None
            else choose_negligible(log_limits, log_reference, max_fraction)
        )
        _save_decision(fname, decision, log_limits, log_reference, max_fraction)
        for region, log_limit in log_limits.items():
            _logger.info(
                "Small region %d: log of its weight's upper limit %.2f, that "
                "of the heaviest large region's weight %s: %s.",
                region,
                log_limit,
                "unknown" if log_reference is None else f"{log_reference:.2f}",
                "dropped" if region in decision[0] else "kept",
            )
    dropped, limit_sum = decision
    rule.drop_small(dropped, limit_sum)
    _logger.info(
        "TIC %d: %d small regions dropped (%s): together at most %.2g of the "
        "heaviest large region's weight.",
        config.tic_id,
        len(dropped),
        dropped,
        limit_sum,
    )
