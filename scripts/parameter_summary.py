"""
The parameter table of a post-processed target's combined posterior.

The best sample and the quantiles of each sampling parameter (and the primary
and secondary masses) over all regions, weighted as in the error budget;
stored in the post-processing file (see
`postprocess_results.write_parameters()`) and shown on the review page.
"""

import numpy

from error_budget import RegionSamples, get_combined_quantile
from local_chain import get_backend, get_group_input, get_local_chain_samples
from sample_params import SampleParams


def get_parameter_values(blobs):
    """
    Return the values of the parameter table's parameters at each position.

    Args:
        blobs(array):    The physical parameters at each position, the last
            axis in the order of `SampleParams`.

    Returns:
        dict:    The sampling parameters, then the primary and secondary
        masses after ``mtotal``, as in the old parameter summary (see
        `chain_analysis.save_parameter_summary()`).
    """

    values = {}
    for index, name in enumerate(SampleParams._fields):
        values[name] = blobs[..., index]
        if name == "mtotal":
            mratio = blobs[..., SampleParams._fields.index("mratio")]
            values["primary_mass"] = values[name] / (1.0 + mratio)
            values["secondary_mass"] = values[name] * mratio / (1.0 + mratio)
    return values


def get_best_sample(log_prob, blobs):
    """Return the highest log-probability and the blob of its position."""

    best = numpy.unravel_index(numpy.argmax(log_prob), log_prob.shape)
    return log_prob[best], blobs[best]


def get_local_region(group_input, weight):
    """
    Return a small region's local-chain samples for the parameter summary.

    Args:
        group_input(dict):    The region's local chain (see
            `local_chain.get_group_input()`).

        weight(float):    The region's weight.

    Returns:
        (RegionSamples, (float, array)):    The samples (all in the region:
        the chain is confined), and the chain's best sample (see
        `get_best_sample()`).
    """

    in_region, _, discard = get_local_chain_samples(group_input)
    local_chain = get_backend(group_input, read_only=True)
    blobs = local_chain.get_blobs()
    return (
        RegionSamples(
            in_region, get_parameter_values(blobs), discard, weight, None
        ),
        get_best_sample(local_chain.get_log_prob(), blobs),
    )


def get_parameter_summary(main_chain, grouping, results, config):
    """
    Return the best sample and the combined posterior's quantiles.

    The quantiles combine the regions as the error budget does (see
    `error_budget.get_combined_quantile()`), weighting each sample by its
    region's weight over the region's number of samples. Each region's
    samples start at its latest start in the error budget: its discard (a
    large region's, or the one stored with a small region's local chain)
    plus the most steps any quantile skipped beyond it, as in the release
    (TEC-156 comment of 2026-12-05). The best sample has the highest
    log-probability in the main chain's window or any local chain.

    Args:
        main_chain(MainChain):    The main chain.

        grouping((array, RegionRule)):    The group of each main-chain
            position and the rule assigning points to regions.

        results((Target, dict)):    The target after its automatic extensions
            (weights in its masses) and the convergence of the large groups
            (their discards).

        config:    The command line configuration (``burn_in``, ``thin`` and
            ``convergence_quantiles``).

    Returns:
        dict:    For each parameter (see `get_parameter_values()`), its value
        in the best sample and its quantile at each of
        ``config.convergence_quantiles``.
    """

    labels, rule = grouping
    target, groups = results
    blobs = main_chain.backend.get_blobs(
        discard=config.burn_in, thin=config.thin
    )
    regions = {
        region: RegionSamples(
            labels == region,
            get_parameter_values(blobs),
            groups[region].discard,
            target.masses[region].weight,
            None,
        )
        for region in rule.large_regions
    }
    candidates = [get_best_sample(main_chain.log_prob, blobs)]
    for region in rule.small_regions:
        regions[region], best = get_local_region(
            get_group_input(
                labels == region,
                main_chain.positions,
                main_chain.log_prob,
                config,
            ),
            target.masses[region].weight,
        )
        candidates.append(best)
    best_values = get_parameter_values(
        max(candidates, key=lambda candidate: candidate[0])[1]
    )
    # Each region from its latest start in the error budget, as the release
    # (see `prepare_sample_release.get_extra_discards()`).
    discards = {
        label: region.discard
        + max(row.chain_errors[label][3] for row in target.budget)
        for label, region in regions.items()
    }
    return {
        name: (
            float(best_value),
            [
                float(get_combined_quantile(regions, name, level, discards))
                for level in config.convergence_quantiles
            ],
        )
        for name, best_value in best_values.items()
    }
