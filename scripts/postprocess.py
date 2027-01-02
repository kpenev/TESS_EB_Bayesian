#!/usr/bin/env python3

"""
Post-process the MCMC chain of one target (TEC-142, TEC-164).

The fraction of the positions in each group of walkers that never exchange
is set by where the walkers started, not by the posterior. So the groups are
found (steps 1a and 1b, walker_groups.py), the small ones that cannot matter
are dropped (negligible_groups.py), the other small ones are sampled by local
chains (step 3, local_chain.py), the weight of each remaining group is found by
bridge sampling (step 4, region_masses.py), and the convergence of each large
group is tested (group_convergence.py).
"""

from glob import glob
from hashlib import sha1
from os import makedirs, path, remove
import logging

from configargparse import ArgumentParser, DefaultsFormatter
import git.repo
import h5py
import numpy

from bridge_sampling import get_useful_draws
from corner_plot import plot_main_chain
from extensions import (
    Target,
    finish_target,
    get_pessimistic_weight,
    weigh_large_regions,
)
from group_convergence import test_groups
from local_groups import (
    divide_regions,
    load_divisions,
    remove_moved_chains,
)
from local_chain import (
    get_group_input,
    get_local_chain_state,
    resolve_small_groups,
)
from main_chain import MainChain
from negligible_groups import drop_negligible
from parameter_summary import get_parameter_summary
from paths import postprocess as postprocess_fname, samples as samples_fname
from postprocess_results import (
    get_error_parts,
    write_parameters,
    write_results,
)
from regions import build_region_rule, check_dropped_mass
from slow_directions import get_window
from walker_groups import (
    find_groups,
    get_found_by,
    get_found_details,
)

_logger = logging.getLogger(__name__)


def parse_command_line(args=None):
    """
    Return the command line configuration.

    Args:
        args([str] or None):    The arguments to parse instead of the
            command line's (e.g. to get the defaults elsewhere).
    """

    parser = ArgumentParser(
        description=__doc__,
        default_config_files=["postprocess.cfg"],
        args_for_writing_out_config_file=["--generate-config-file"],
        args_for_setting_config_path=["--config-file", "-c"],
        formatter_class=DefaultsFormatter,
        ignore_unknown_config_file_keys=False,
    )
    parser.add_argument("tic_id", type=int, help="The TIC ID to process.")
    parser.add_argument(
        "--samples-fname-pattern",
        default=samples_fname,
        help="The samples file, with ``{tic_id}`` substituted.",
    )
    parser.add_argument(
        "--burn-in",
        type=int,
        default=20000,
        help="A coarse cut at the start: steps before it are not used. Each "
        "large group's own start discard is found after it. The cut is needed "
        "because finding the groups uses the whole window: walkers passing "
        "through holes during the initial spread make the holes look like "
        "small groups that need local chains.",
    )
    parser.add_argument(
        "--thin",
        type=int,
        default=10,
        help="Use every this many steps after the burn-in. Moves between "
        "groups that return within this many steps are not counted, which "
        "only makes splits more likely (the safe direction).",
    )
    parser.add_argument(
        "--group-max-dip",
        type=float,
        default=0.05,
        help="A split is tried only if somewhere between its halves the "
        "density of the walkers' moves is below this fraction of that typical "
        "of the sparser half (split_boundary.py). It is kept only if walkers "
        "also do not mix between the halves (walker_mixing.py).",
    )
    parser.add_argument(
        "--group-min-large-walkers",
        type=int,
        default=32,
        help="Groups with a median over steps of fewer walkers present than "
        "this cannot be trusted to sample their region (the stretch move "
        "needs at least ndim + 1 = 22 walkers present at once, with some "
        "margin); they get local chains and are drawn with slightly larger "
        "points in the corner plot.",
    )
    parser.add_argument(
        "--unconverged-log-margin",
        type=float,
        default=numpy.log(10.0),
        help="A small region whose local chain is unresolved counts in the "
        "error budget with a pessimistic weight: its log weight raised by 3 "
        "times its upper error plus this margin, for a bridge fitted to "
        "unconverged samples (1 if its log-probability quantiles have not "
        "converged either).",
    )
    parser.add_argument(
        "--walker-link-factor",
        type=float,
        default=1.5,
        help="Within a coarse group, two walkers are linked if their closest "
        "approach is at most this times the larger of their spreads (median "
        "distance of a walker's positions from their mean), whitened by the "
        "walkers' own covariances or, if they have too few positions, by the "
        "closest large group's.",
    )
    parser.add_argument(
        "--walker-min-stay-fraction",
        type=float,
        default=0.5,
        help="An isolated set of walkers becomes a group only if they spend "
        "at least this fraction of the window there; otherwise it is logged "
        "as an excursion.",
    )
    parser.add_argument(
        "--max-dropped-mass",
        type=float,
        default=0.001,
        help="Excursions into small regions are dropped (TEC-161). If those "
        "that would otherwise belong to a large region are more than this "
        "fraction of the posterior (their share of the region's positions "
        "times its weight), the run stops for a review.",
    )
    parser.add_argument(
        "--local-chains",
        action="store_true",
        help="Run (or resume) the local chains of the small groups that are "
        "not dropped (step 3; needs the target's likelihood, so run from "
        "the scripts directory).",
    )
    parser.add_argument(
        "--local-chain-walkers",
        type=int,
        default=64,
        help="Walkers per local chain: a multiple of twice --num-parallel, "
        "since emcee evaluates the two halves of the ensemble in turn.",
    )
    parser.add_argument(
        "--local-chain-block",
        type=int,
        default=500,
        help="Local chains run this many steps between convergence checks.",
    )
    parser.add_argument(
        "--local-chain-run-steps",
        type=int,
        default=5000,
        help="Each run adds this many steps to a local chain, or fewer if it "
        "converges sooner (extensions always add all of them). An unconverged "
        "chain is resumed by the next run.",
    )
    parser.add_argument(
        "--local-chain-min-main-steps",
        type=int,
        default=1000000,
        help="Local chains always run if the main chain has at least this "
        "many steps (with the burn-in).",
    )
    parser.add_argument(
        "--local-chain-max-error-factor",
        type=float,
        default=2.0,
        help="With a shorter main chain, local chains run only if the errors "
        "that only more main-chain sampling can reduce are below this times "
        "--convergence-max-error at every quantile, from the large groups "
        "alone. Otherwise the target needs main-chain sampling first, which "
        "would change the groups. The same limit decides if local chains and "
        "draws are still extended for a target that needs more main-chain "
        "sampling, so its review can accept a larger error instead. Above 1.",
    )
    parser.add_argument(
        "--leak-percentile",
        type=float,
        default=99.9,
        help="Not used at present (local chains are confined to their "
        "regions). A local chain would have leaked into a large group if any "
        "of its positions is within this percentile of the group's own "
        "squared distances from its mean (whitened by the group's "
        "covariance).",
    )
    parser.add_argument(
        "--bridge-max-components",
        type=int,
        default=8,
        help="Reference densities for bridge sampling are Gaussian mixtures "
        "of at most this many components (step 4).",
    )
    parser.add_argument(
        "--bridge-samples-per-parameter",
        type=float,
        default=10.0,
        help="Mixtures need at least this many distinct positions per "
        "parameter of each component (252 parameters each in 21-D), which "
        "caps the number of components.",
    )
    parser.add_argument(
        "--bridge-mixture-inits",
        type=int,
        default=5,
        help="Each mixture is the best of this many initializations.",
    )
    parser.add_argument(
        "--bridge-mixture-max-iterations",
        type=int,
        default=1000,
        help="Fitting a mixture fails if it has not converged after this many "
        "iterations.",
    )
    parser.add_argument(
        "--bridge-draws",
        type=int,
        default=5000,
        help="Draws from each cross-fitted reference density (two per "
        "region), each costing one likelihood evaluation.",
    )
    parser.add_argument(
        "--bridge-min-useful-draws",
        type=float,
        default=10.0,
        help="A half of a region's bridge resting on fewer useful draws than "
        "this (one over the square of the relative error from the draws) is "
        "repeated with more mixture components. If that does not help, the "
        "region's weight has failed and the target goes to review.",
    )
    parser.add_argument(
        "--convergence-quantiles",
        type=float,
        nargs="+",
        default=[0.1, 0.5, 0.9],
        help="The quantiles of each quantity at which the convergence of each "
        "large group is tested.",
    )
    parser.add_argument(
        "--convergence-max-error",
        type=float,
        default=0.01,
        help="A target has converged if, at each quantile of the combined "
        "posterior, the error of its CDF (from the chains and the regions' "
        "weights, with the lower bounds of their log evidences' errors) is at "
        "most this.",
    )
    parser.add_argument(
        "--extension-main-margin",
        type=float,
        default=0.95,
        help="Samples are extended automatically only if, with unlimited "
        "draws and local-chain steps, the error of the combined CDF (upper "
        "bounds) is at most this times --convergence-max-error at every "
        "quantile; otherwise the target needs more main-chain sampling. "
        "In (0, 1]; 1 switches the margin off (TEC-147 comment of "
        "2026-12-06 on the margins).",
    )
    parser.add_argument(
        "--extension-local-margin",
        type=float,
        default=0.98,
        help="Local chains are extended until, with unlimited draws, the "
        "error of the combined CDF (upper bounds) is at most this times "
        "--convergence-max-error at every quantile; then draws are added. "
        "In (0, 1], and at least --extension-main-margin.",
    )
    parser.add_argument(
        "--extension-max-draws",
        type=int,
        default=200000,
        help="Automatic extensions give a region at most this many bridge "
        "draws per half; a target needing more is sent to review.",
    )
    parser.add_argument(
        "--extension-max-local-steps",
        type=int,
        default=20000,
        help="Automatic extensions run a local chain to at most this many "
        "steps; a target needing more is sent to review.",
    )
    parser.add_argument(
        "--declared-converged-regions",
        type=int,
        nargs="*",
        default=[],
        help="Small regions (numbered as post-processing numbers them for the "
        "chain's current length) whose local chains the review declared "
        "converged (postprocess_prsa_regions): they are marked so in the "
        "post-processing file before the local chains run.",
    )
    parser.add_argument(
        "--postprocess-fname-pattern",
        default=postprocess_fname,
        help="The post-processing file, with ``{tic_id}`` substituted. It "
        "holds the local chains, resumed from it on a rerun, and the results; "
        "it is updated in place, never recreated.",
    )
    parser.add_argument(
        "--num-parallel",
        type=int,
        default=16,
        help="The number of processes looking for gaps between groups and "
        "evaluating the likelihood for local chains.",
    )
    parser.add_argument(
        "--worker-max-tasks",
        type=int,
        default=25600,
        help="Likelihood evaluations per worker process before it is "
        "replaced (as in mcmc_sampling.py).",
    )
    parser.add_argument(
        "--walker-max-points",
        type=int,
        default=200,
        help="Each walker is represented by at most this many of its "
        "distinct positions (chosen at random) when finding closest "
        "approaches.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the random number generator used by the search for gaps "
        "and by the choice of points to plot.",
    )
    parser.add_argument(
        "--corner-plot-fname",
        default=None,
        help="If given, a corner plot of the positions colored by group is "
        "saved here (``{tic_id}`` is substituted).",
    )
    parser.add_argument(
        "--chain-expression",
        default=[],
        action="append",
        help="A quantity to include in the corner plot, as "
        "<NAME>=<EXPRESSION>[:<MIN>:<MAX>] (as for visualize.py). Without "
        "any, all blob entries and logprob are shown.",
    )
    parser.add_argument(
        "--corner-max-points",
        type=int,
        default=20000,
        help="Draw at most this many points of each group from each chain in "
        "the corner plot (chosen at random), so small groups stay visible.",
    )
    config = parser.parse_args(args)
    for name in ("extension_main_margin", "extension_local_margin"):
        if not 0 < getattr(config, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be in (0, 1].")
    if config.extension_local_margin < config.extension_main_margin:
        parser.error(
            "--extension-local-margin must be at least --extension-main-margin."
        )
    if config.local_chain_max_error_factor <= 1:
        parser.error("--local-chain-max-error-factor must be above 1.")
    return config


def start_results_file(rule, config):
    """
    Start the post-processing file afresh unless it is for the same regions.

    Everything in the file depends on the main chain's groups: the bridge
    draws (tied to the samples) and the confined local chains (tied to the
    region boundaries). So the file records a fingerprint of the region of
    each main-chain position. A file with another one, because the chain grew
    (TEC-147 comment of 2026-12-05) or is grouped differently, or with none
    (from before it was recorded) is deleted together with its local chains'
    unsaved-steps files. One with the same fingerprint is continued: its local
    chains resume and its draws are reused.

    Args:
        rule(RegionRule):    The rule assigning points to regions.

        config:    The command line configuration.
    """

    digest = sha1(numpy.ascontiguousarray(rule.labels, dtype=int).tobytes())
    digest.update(
        repr(
            (rule.labels.shape, rule.large_regions, rule.small_regions)
        ).encode()
    )
    fingerprint = digest.hexdigest()
    fname = config.postprocess_fname_pattern.format(tic_id=config.tic_id)
    makedirs(path.dirname(fname) or ".", exist_ok=True)
    if path.exists(fname):
        with h5py.File(fname, "r") as results:
            done_for = results.attrs.get("chain_steps")
            if results.attrs.get("region_fingerprint") == fingerprint:
                return
        side_files = glob(f"{path.splitext(fname)[0]}.*.unsaved_steps")
        for stale_fname in [fname] + side_files:
            remove(stale_fname)
        _logger.warning(
            "TIC %d: the post-processing file %s was for other regions than "
            "those found now (results for a chain of %s steps): deleted it and "
            "%d unsaved-steps files, starting afresh.",
            config.tic_id,
            repr(fname),
            done_for,
            len(side_files),
        )
    with h5py.File(fname, "a") as results:
        results.attrs["region_fingerprint"] = fingerprint


def declare_converged(main_chain, labels, small_regions, config):
    """
    Mark the local chains the review declared converged.

    Each region of ``config.declared_converged_regions`` must be a small
    region whose local chain is already in the post-processing file and past
    its burn-in: its log-probability quantiles converged after its stored
    discard (TEC-150 comment of 2026-12-05). Its verdict becomes "declared
    converged", which the local chains and the error budget honour (see
    `local_chain.resolve_small_groups()`).

    Args:
        main_chain(MainChain):    The main chain.

        labels(array):    The group of each main-chain position.

        small_regions([int]):    The small regions of this run.

        config:    The command line configuration.

    Raises:
        ValueError:    If a declared region is not a small region, has no
            local chain yet, or its local chain is not past its burn-in.
    """

    for region in config.declared_converged_regions:
        if region not in small_regions:
            raise ValueError(
                f"TIC {config.tic_id}: region {region}, declared converged, "
                f"is not a small region of this run ({small_regions})."
            )
        group_input = get_group_input(labels, region, main_chain, config)
        with h5py.File(group_input["fname"], "a") as results:
            if group_input["chain_name"] not in results:
                raise ValueError(
                    f"TIC {config.tic_id}: region {region}, declared "
                    "converged, has no local chain."
                )
            chain_attrs = results[group_input["chain_name"]].attrs
            if not chain_attrs.get("log_prob_converged", False):
                raise ValueError(
                    f"TIC {config.tic_id}: region {region}, declared "
                    "converged, has a local chain not past its burn-in (its "
                    "log-probability quantiles did not converge)."
                )
            chain_attrs["verdict"] = "declared converged"
        _logger.info(
            "TIC %d: the local chain of region %d is declared converged.",
            config.tic_id,
            region,
        )


def save_results(main_chain, grouping, rule, results, config):
    """
    Write the results to the post-processing file (TEC-142 stage B).

    Args:
        main_chain(MainChain):    The main chain.

        grouping((array, array, [dict], dict)):    The group and the coarse
            group of each main-chain position, the splits tested and the
            closest approach of each isolated group (see
            `walker_groups.find_groups()`). They tell how each region was
            found.

        rule(RegionRule):    Assigns points to regions. Its ``labels``, the
            region of each main-chain position, are the ones stored (see
            `regions.build_region_rule()`).

        results((Target, dict, str)):    The target after its automatic
            extensions, with each region's mass and the error budget, which
            decides whether it has converged (see `extensions.finish_target()`);
            the convergence of the large groups (see
            `group_convergence.test_groups()`); and why the extensions stopped.

        config:    The command line configuration.
    """

    labels = rule.labels
    target, groups, reason = results
    regions = {}
    for region in rule.large_regions + rule.small_regions:
        mass = target.masses[region]
        attributes = {
            "weight": mass.weight,
            "log_weight_error_lower": mass.log_weight_error_lower,
            "log_weight_error_upper": mass.log_weight_error_upper,
            "chain_fraction": mass.chain_fraction,
            "large": region in rule.large_regions,
            "draw_batches": target.get_draw_batches(region),
            "found_by": get_found_by(region, *grouping[:2]),
        }
        attributes.update(
            get_found_details(region, attributes["found_by"], grouping)
        )
        if mass.estimate is not None:
            attributes.update(
                log_evidence=mass.estimate.log_evidence,
                error_lower=mass.estimate.error_lower,
                error_upper=mass.estimate.error_upper,
                useful_draws=[
                    get_useful_draws(half) for half, _ in mass.estimate.halves
                ],
                num_components=[
                    components for _, components in mass.estimate.halves
                ],
                **get_error_parts(mass.estimate),
            )
        if region in groups:
            attributes["discard"] = groups[region].discard * config.thin
            attributes["convergence"] = [
                (
                    test.quantity,
                    test.level,
                    test.value,
                    test.error,
                    test.mixing.mixed,
                    test.mixing.discard * config.thin,
                    test.mixing.fit.get_burn_in() * config.thin,
                    test.mixing.mean_steps * config.thin,
                )
                for test in groups[region].tests
            ]
        else:
            group_input = get_group_input(labels, region, main_chain, config)
            pessimistic_weight = get_pessimistic_weight(
                mass, group_input, config
            )
            attributes.update(
                local_chain=group_input["chain_name"],
                local_chain_steps=target.get_local_steps(region),
                local_chain_verdict=get_local_chain_state(group_input)[0],
                pessimistic_weight=(
                    numpy.nan
                    if pessimistic_weight is None
                    else pessimistic_weight
                ),
            )
        regions[region] = attributes
    write_results(
        config.postprocess_fname_pattern.format(tic_id=config.tic_id),
        {
            "tic_id": config.tic_id,
            "chain_file": main_chain.backend.filename,
            "chain_steps": main_chain.backend.iteration,
            "burn_in": config.burn_in,
            "thin": config.thin,
            # The last steps of the chain, which the groups were found from.
            "grouping_steps": grouping[0].shape[0] * config.thin,
            "seed": config.seed,
            "git_hash": str(
                git.repo.Repo(
                    path.dirname(path.dirname(path.abspath(__file__)))
                ).commit()
            ),
            # Not if the run stopped for a review the budget does not see
            # (see `check_dropped_mass()`).
            "converged": reason == "converged",
            "stop_reason": reason,
            "dropped_regions": numpy.array(rule.dropped_regions, dtype=int),
            # Relative to the weight of the heaviest large region.
            "dropped_weight_limit": rule.dropped_limit,
            "unweighed_regions": numpy.array(rule.unweighed_regions, dtype=int),
            # The review's settings this run used (postprocess_prsa and
            # postprocess_prsa_regions): a rerun is due when they change.
            "extension_max_draws": config.extension_max_draws,
            "extension_max_local_steps": config.extension_max_local_steps,
            "convergence_max_error": config.convergence_max_error,
            "extension_main_margin": config.extension_main_margin,
            "extension_local_margin": config.extension_local_margin,
            "declared_converged_regions": numpy.array(
                sorted(config.declared_converged_regions), dtype=int
            ),
        },
        labels,
        regions,
        target.budget,
    )


def process_regions(main_chain, grouping, config):
    """
    Weigh the regions, dividing the small ones as their local chains show.

    Everything after the grouping of the main chain is repeated whenever a
    small region is divided (see `local_groups.divide_regions()`): right after
    the local chains first ran, and after their automatic extensions. The
    local chains only run once the main chain is long or nearly converged (see
    `extensions.weigh_large_regions()`).

    Args:
        main_chain(MainChain):    The main chain.

        grouping(tuple):    What `walker_groups.find_groups()` returned.

        config:    The command line configuration.

    Returns:
        (tuple, RegionRule, dict, (Target, dict, str)):
            The grouping with the labels after the divisions, the rule
            assigning points to regions, the dropped excursions' share of each
            large region's positions (see `regions.build_region_rule()`), and
            the results (see `save_results()`).
    """

    def make_rule():
        """Return the rule for the current labels."""

        return build_region_rule(
            main_chain,
            {
                "splits": grouping[2],
                "coarse_labels": grouping[1],
                "labels": grouping[0],
                "excursions": grouping[4],
            },
            config,
        )

    rule, dropped_fractions = make_rule()
    start_results_file(rule, config)
    divided = load_divisions(config)
    searched = {}
    while True:
        if divided is not None:
            grouping = (divided, *grouping[1:])
            rule, dropped_fractions = make_rule()
            remove_moved_chains(main_chain, rule, config)
        # From here on the labels are the regions: excursions in small regions
        # given to large ones (TEC-161).
        convergence = test_groups(
            main_chain, rule.labels, rule.large_regions, config
        )
        drop_negligible(
            main_chain,
            rule,
            grouping[:3],
            {region: test.discard for region, test in convergence[0].items()},
            config,
        )
        declare_converged(main_chain, rule.labels, rule.small_regions, config)
        target = weigh_large_regions(main_chain, rule, convergence, config)
        if target is None:
            small_samples = resolve_small_groups(
                main_chain, rule.labels, rule, config
            )[1]
            divided = divide_regions(
                main_chain, grouping[0], rule, searched, config
            )
            if divided is not None:
                continue
            target = Target(
                main_chain,
                (rule.labels, rule),
                (*convergence, small_samples),
                config,
            )
        reason = finish_target(target, rule, config)
        # The chains may have been extended.
        divided = divide_regions(
            main_chain, grouping[0], rule, searched, config
        )
        if divided is None:
            return (
                grouping,
                rule,
                dropped_fractions,
                (target, convergence[0], reason),
            )


def main(config, main_chain=None):
    """
    Find and report the coarse groups of one target's walkers.

    Args:
        config:    The command line configuration.

        main_chain(MainChain or None):    The main chain to post-process
            (e.g. a toy posterior's, a subclass); None reads the target's
            samples file.

    Returns:
        (RegionRule, dict, list) or None:    The rule assigning points to
            bridge-sampling regions, the mass of each region and the error
            budget of the combined posterior after the automatic extensions
            (see `extensions.finish_target()`), or None without
            ``config.local_chains`` (small groups are then unresolved).
    """

    if main_chain is None:
        main_chain = MainChain(config)
    _logger.info(
        "TIC %d: %d steps after burn-in %d (every %d), %d walkers.",
        config.tic_id,
        main_chain.positions.shape[0],
        config.burn_in,
        config.thin,
        main_chain.positions.shape[1],
    )
    window = get_window(main_chain.positions, config.thin)
    # Labels, coarse labels, splits, isolated separations, excursions.
    grouping = find_groups(main_chain.positions, config, window)
    labels = grouping[0]
    for group in range(labels.max() + 1):
        here = labels == group
        _logger.info(
            "Group %d: %.3f of positions, %d walkers ever, %d always, median "
            "%g present.",
            group,
            here.mean(),
            here.any(axis=0).sum(),
            here.all(axis=0).sum(),
            numpy.median(here.sum(axis=1)),
        )
    if config.corner_plot_fname is not None:
        plot_main_chain(main_chain, labels, set(), config)
    if not config.local_chains:
        return None
    grouping, rule, dropped_fractions, (target, groups, reason) = (
        process_regions(main_chain, grouping, config)
    )
    reason = check_dropped_mass(
        dropped_fractions, target.masses, reason, config
    )
    save_results(
        main_chain,
        grouping[:4],
        rule,
        (target, groups, reason),
        config,
    )
    write_parameters(
        config.postprocess_fname_pattern.format(tic_id=config.tic_id),
        get_parameter_summary(
            main_chain, (rule.labels, rule), (target, groups), config
        ),
        config.convergence_quantiles,
    )
    return rule, target.masses, target.budget


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # It logs every step it saves.
    logging.getLogger("hacked_emcee_hdf5_backend").setLevel(logging.WARNING)
    main(parse_command_line())
