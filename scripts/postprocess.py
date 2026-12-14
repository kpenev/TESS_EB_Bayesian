#!/usr/bin/env python3

"""
Post-process the MCMC chain of one target (TEC-142).

The fraction of the positions in each group of walkers that never exchange
is set by where the walkers started, not by the posterior. So the groups are
found (steps 1a and 1b, walker_groups.py), small ones whose walkers barely
move are discarded, the other small ones are sampled by local chains (step 3,
local_chain.py), the weight of each remaining group is found by bridge
sampling (step 4, region_masses.py), and the convergence of each large group
is tested (group_convergence.py). Correcting the posterior for the weights is
not implemented yet.
"""

from glob import glob
from os import path, remove
import logging

from configargparse import ArgumentParser, DefaultsFormatter
from corner import corner
import git.repo
import h5py
from matplotlib import pyplot
from matplotlib.lines import Line2D
import numpy
import pandas

from chain_analysis import get_chain_expressions
from extensions import finish_target, get_pessimistic_weight
from group_convergence import test_groups
from local_chain import (
    get_group_input,
    get_local_chain_state,
    resolve_small_groups,
)
from main_chain import MainChain
from parameter_summary import get_parameter_summary
from paths import postprocess as postprocess_fname, samples as samples_fname
from postprocess_figure import group_colors
from postprocess_results import (
    get_error_parts,
    write_parameters,
    write_results,
)
from regions import build_region_rule, check_dropped_mass
from sample_params import SampleParams
from walker_groups import (
    find_groups,
    get_found_by,
    get_found_details,
    is_large,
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
        default=0.2,
        help="A split is tried only if the density between the two halves, "
        "along the line joining their means, drops below this fraction of "
        "the lower of the two peaks. It is kept only if walkers also do not "
        "mix between the halves (walker_mixing.py).",
    )
    parser.add_argument(
        "--group-min-split-walkers",
        type=int,
        default=44,
        help="Groups with fewer walkers ever in them are not bisected: "
        "neither half could have ndim + 1 = 22 walkers, and smaller groups "
        "are found by step 1b. Counted as walkers ever, not present, and "
        "deliberately below twice --group-min-large-walkers: a gap missed "
        "here gives a wrong weight silently, while splitting into two small "
        "halves only costs local chains.",
    )
    parser.add_argument(
        "--group-histogram-bins",
        type=int,
        default=50,
        help="The number of histogram bins for the density dip, spanning "
        "from half the distance between the two means before the first to "
        "half of it after the second.",
    )
    parser.add_argument(
        "--group-kmeans-restarts",
        type=int,
        default=50,
        help="Each bisection tries this many 2-means runs and keeps the split "
        "with the fewest crossings per position of its smaller half, of those "
        "with a low enough dip between whose halves walkers do not mix. About "
        "0.35 s per run per 400 000 positions.",
    )
    parser.add_argument(
        "--group-kmeans-max-iterations",
        type=int,
        default=10000,
        help="A 2-means run that does not converge strictly (no label "
        "changes) within this many iterations is dropped; post-processing "
        "fails only if every run of a group does. On a group close to "
        "isotropic after standardization no direction is clearly best, and "
        "runs can take over a thousand iterations (a toy with isotropic "
        "Gaussian modes took 256 to 1348).",
    )
    parser.add_argument(
        "--group-min-large-walkers",
        type=int,
        default=32,
        help="Groups with a median over steps of fewer walkers present than "
        "this cannot be trusted to sample their region (the stretch move "
        "needs at least ndim + 1 = 22 walkers present at once, with some "
        "margin); they get local chains and are drawn with large, opaque "
        "markers in the corner plot.",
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
        "--stuck-max-log-mass",
        type=float,
        default=numpy.log(1e-3),
        help="Walkers that stay in the smaller half of a split walkers do "
        "not mix across, for the whole window, are stuck (discarded, and the "
        "group split again without them) if a bound on the log of their "
        "pocket's mass relative to the rest of the group is at most this: "
        "their best log-probability minus that of the group's other walkers, "
        "plus half the log ratio of the determinants of the covariances of "
        "the group's and the other walkers' positions.",
    )
    parser.add_argument(
        "--walker-link-factor",
        type=float,
        default=1.5,
        help="Within a coarse group, two walkers are linked if their closest "
        "approach (whitened by the group's covariance) is at most this times "
        "the larger of their spreads (median distance of a walker's "
        "positions from their mean).",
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
        "--discard-move-fraction",
        type=float,
        default=0.1,
        help="Groups with fewer than --group-min-large-walkers walkers, all "
        "moving less often than this times the median move rate of all "
        "walkers, are discarded as walkers stuck in small holes.",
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
        "not discarded (step 3; needs the target's likelihood, so run from "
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
        "--local-chain-max-steps",
        type=int,
        default=5000,
        help="At most this many steps are added to a local chain per run; "
        "an unconverged one is resumed by the next run.",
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
        "--bridge-samples-per-parameter",
        type=float,
        default=10.0,
        help="Mixtures need at least this many effective samples per "
        "parameter of each component (252 parameters each in 21-D), which "
        "caps the number of components.",
    )
    parser.add_argument(
        "--bridge-noise-factor",
        type=float,
        default=2.0,
        help="The mixture used has the fewest components whose held-out score "
        "is within this many standard errors of the best one's.",
    )
    parser.add_argument(
        "--bridge-draws",
        type=int,
        default=5000,
        help="Draws from each cross-fitted reference density (two per "
        "region), each costing one likelihood evaluation.",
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
        help="The number of processes evaluating the likelihood for local "
        "chains.",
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
        help="Seed of the random number generator used by 2-means and by "
        "the choice of points to plot.",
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
        help="Draw at most this many points of each group in the corner "
        "plot (chosen at random), so small groups stay visible.",
    )
    config = parser.parse_args(args)
    for name in ("extension_main_margin", "extension_local_margin"):
        if not 0 < getattr(config, name) <= 1:
            parser.error(f"--{name.replace('_', '-')} must be in (0, 1].")
    if config.extension_local_margin < config.extension_main_margin:
        parser.error(
            "--extension-local-margin must be at least --extension-main-margin."
        )
    return config


def get_move_rates(backend, burn_in, chunk_size=1000):
    """
    Return the fraction of steps after the burn-in in which each walker moved.

    Every step is used (not thinned), read ``chunk_size`` steps at a time.

    Args:
        backend(HDFBackend):    The samples file's chain.

        burn_in(int):    The steps to skip.

    Returns:
        array:    The move rate of each walker.
    """

    num_steps = backend.iteration
    moves = 0
    with backend.open() as samples_file:
        chain = samples_file[backend.name]["chain"]
        previous = chain[burn_in]
        for first in range(burn_in + 1, num_steps, chunk_size):
            positions = chain[first : min(first + chunk_size, num_steps)]
            moves = moves + numpy.sum(
                numpy.any(
                    numpy.concatenate([previous[None], positions[:-1]])
                    != positions,
                    axis=-1,
                ),
                axis=0,
            )
            previous = positions[-1]
    return moves / (num_steps - burn_in - 1)


def find_discarded_groups(labels, move_rates, config):
    """
    Return the small groups whose walkers barely move.

    A walker's move rate is roughly the size of the acceptable region around
    it (along the directions it proposes in) over its distance to the
    walkers it pairs with. A walker stuck in its own small hole accepts
    almost nothing, while a lone walker in a broad region moves about as
    often as the slow walkers of a large group. Small groups (see
    `walker_groups.is_large()`) whose walkers all move less often than
    ``config.discard_move_fraction`` times the median move rate of all
    walkers are discarded.

    Args:
        labels(array):    The group of each position, shape (steps,
            walkers).

        move_rates(array):    The move rate of each walker (see
            `get_move_rates()`).

        config:    The command line configuration.

    Returns:
        set:    The discarded groups.
    """

    threshold = config.discard_move_fraction * numpy.median(move_rates)
    discarded = set()
    for group in range(labels.max() + 1):
        in_group = labels == group
        if (
            not is_large(in_group, config.group_min_large_walkers)
            and (move_rates[in_group.any(axis=0)] < threshold).all()
        ):
            discarded.add(group)
    return discarded


def get_plot_ranges(plot_data, ranges):
    """
    Return explicit plot ranges, shared by all groups.

    Args:
        plot_data(pandas.DataFrame):    The quantities to plot (one column
            each) at every position.

        ranges([float or (float, float)]):    The range of each column, as
            `chain_analysis.get_chain_expressions()` returns them: (min, max)
            or the fraction of the values to include (centered quantiles).

    Returns:
        [(float, float)]:    The (min, max) of each column.
    """

    result = []
    for column, column_range in zip(plot_data.columns, ranges):
        if numpy.ndim(column_range) == 0:
            values = plot_data[column].to_numpy()
            low, high = numpy.quantile(
                values[numpy.isfinite(values)],
                [0.5 - 0.5 * column_range, 0.5 + 0.5 * column_range],
            )
        else:
            low, high = column_range
        if low == high:
            low, high = low - 0.5, high + 0.5
        result.append((low, high))
    return result


def rescale_histograms(figure, num_columns):
    """
    Scale every group's histogram in a corner plot to a maximum of 1.

    So small groups stay visible next to large ones (their fractions are in
    the legend). This also undoes corner fixing the histograms' y ranges to
    the group drawn last.

    Args:
        figure:    The corner plot.

        num_columns(int):    The number of quantities plotted.
    """

    for axis in numpy.diag(
        numpy.array(figure.axes).reshape(num_columns, num_columns)
    ):
        for patch in axis.patches:
            vertices = patch.get_xy()
            if vertices[:, 1].max() > 0:
                vertices[:, 1] /= vertices[:, 1].max()
                patch.set_xy(vertices)
        axis.set_ylim(0, 1.1)


def plot_groups(labels, plot_data, ranges, discarded, config):
    """
    Save a corner plot of the walker positions, colored by group.

    Each group gets its own color: its positions as points (at most
    ``config.corner_max_points`` of them; larger and opaque for small groups,
    see `walker_groups.is_large()`, so they stay visible) and histograms each
    scaled to a maximum of 1 (see
    `rescale_histograms()`); the legend gives each group's fraction of all
    positions and marks discarded groups.

    Args:
        labels(array):    The group of each position, shape (steps,
            walkers).

        plot_data(pandas.DataFrame):    The quantities to plot at each
            position, in the order of ``labels.flatten()``.

        ranges:    The range of each column (see `get_plot_ranges()`).

        discarded(set):    The discarded groups (see
            `find_discarded_groups()`).

        config:    The command line configuration (``corner_plot_fname``,
            ``corner_max_points``, ``group_min_large_walkers``, ``seed`` and
            ``tic_id``).
    """

    flat_labels = labels.flatten()
    rng = numpy.random.default_rng(config.seed)
    plot_ranges = get_plot_ranges(plot_data, ranges)
    figure = None
    legend_handles = []
    for group in range(flat_labels.max() + 1):
        indices = numpy.flatnonzero(flat_labels == group)
        fraction = indices.size / flat_labels.size
        num_walkers = (labels == group).any(axis=0).sum()
        if indices.size > config.corner_max_points:
            indices = rng.choice(
                indices, config.corner_max_points, replace=False
            )
        # corner refuses fewer samples than dimensions; repeated positions
        # (weighted down accordingly) leave the plot unchanged.
        if indices.size <= len(plot_data.columns):
            indices = numpy.tile(
                indices, len(plot_data.columns) // indices.size + 1
            )
        # The groups' colors of the review figure (wrap around).
        color = group_colors[group % len(group_colors)]
        figure = corner(
            plot_data.iloc[indices].to_numpy(),
            fig=figure,
            range=plot_ranges,
            weights=numpy.full(indices.size, fraction / indices.size),
            color=color,
            labels=list(plot_data.columns),
            plot_density=False,
            # Keeps the axis labels clear of the (rotated) tick labels.
            labelpad=0.3,
            max_n_ticks=4,
            plot_contours=False,
            data_kwargs=(
                {"alpha": 0.2, "ms": 1.0}
                if is_large(labels == group, config.group_min_large_walkers)
                else {"alpha": 1.0, "ms": 3.0}
            ),
            hist_kwargs={"color": color},
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                color=color,
                label=f"group {group}: {fraction:.3f} of positions, "
                f"{num_walkers} walkers"
                + (" (discarded)" if group in discarded else ""),
            )
        )
    rescale_histograms(figure, len(plot_data.columns))
    # Wider gaps than corner's (every call resets them): tick labels of
    # neighbouring panels do not overlap, and the axis labels moved out by
    # labelpad fit in the margins.
    figure.subplots_adjust(left=0.12, bottom=0.12, wspace=0.15, hspace=0.15)
    figure.legend(handles=legend_handles, loc="upper right")
    pyplot.savefig(config.corner_plot_fname.format(tic_id=config.tic_id))
    pyplot.close(figure)


def plot_main_chain(main_chain, labels, discarded, config):
    """
    Make the corner plot of the main chain's positions, colored by group.

    Args:
        main_chain(MainChain):    The main chain.

        labels(array):    The group of each position, shape (steps,
            walkers).

        discarded(set):    The discarded groups.

        config:    The command line configuration (see `plot_groups()`).
    """

    blobs = main_chain.backend.get_blobs(
        discard=config.burn_in, thin=config.thin
    )
    log_prob = main_chain.log_prob.flatten()
    plot_data = pandas.DataFrame(
        blobs.reshape(-1, blobs.shape[-1]), columns=SampleParams._fields
    )
    plot_data.insert(
        0, "logprob", log_prob - log_prob[numpy.isfinite(log_prob)].min()
    )
    plot_data, ranges = get_chain_expressions(
        plot_data, config.chain_expression
    )
    plot_groups(labels, plot_data, ranges, discarded, config)


def start_results_file(chain_steps, config):
    """
    Start the post-processing file afresh if the chain grew since it began.

    Everything in the file depends on the chain's length: the groups and
    regions, the bridge draws (tied to the samples) and the confined local
    chains (tied to the region boundaries). So a file whose results are for
    another length (its ``chain_steps``) is deleted together with its local
    chains' unsaved-steps files, and post-processing starts afresh (TEC-147
    comment of 2026-12-05). A file without results (an interrupted run) is
    continued: its local chains resume and its draws are reused. Its chain
    cannot have grown meanwhile, since a target goes back to sampling only
    after its completed results were reviewed.

    Args:
        chain_steps(int):    The chain's current length.

        config:    The command line configuration.
    """

    fname = config.postprocess_fname_pattern.format(tic_id=config.tic_id)
    if not path.exists(fname):
        return
    with h5py.File(fname, "r") as results:
        done_for = results.attrs.get("chain_steps")
    if done_for is None or int(done_for) == chain_steps:
        return
    side_files = glob(f"{path.splitext(fname)[0]}.*.unsaved_steps")
    for stale_fname in [fname] + side_files:
        remove(stale_fname)
    _logger.warning(
        "TIC %d: the post-processing file %s has results for a chain of %d "
        "steps, which now has %d: deleted it and %d unsaved-steps files, "
        "starting afresh.",
        config.tic_id,
        repr(fname),
        done_for,
        chain_steps,
        len(side_files),
    )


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
        group_input = get_group_input(
            labels == region, main_chain.positions, main_chain.log_prob, config
        )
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
            group_input = get_group_input(
                labels == region,
                main_chain.positions,
                main_chain.log_prob,
                config,
            )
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
    if config.local_chains:
        start_results_file(main_chain.backend.iteration, config)
    _logger.info(
        "TIC %d: %d steps after burn-in %d (every %d), %d walkers.",
        config.tic_id,
        main_chain.positions.shape[0],
        config.burn_in,
        config.thin,
        main_chain.positions.shape[1],
    )
    # Labels, coarse labels, splits, stuck groups, isolated separations.
    grouping = find_groups(main_chain.positions, main_chain.log_prob, config)
    labels = grouping[0]
    move_rates = get_move_rates(main_chain.backend, config.burn_in)
    discarded = find_discarded_groups(labels, move_rates, config).union(
        grouping[3]
    )
    for group in range(labels.max() + 1):
        here = labels == group
        _logger.info(
            "Group %d: %.3f of positions, %d walkers ever, %d always, median "
            "%g present, median move rate %.3f of all walkers' median%s.",
            group,
            here.mean(),
            here.any(axis=0).sum(),
            here.all(axis=0).sum(),
            numpy.median(here.sum(axis=1)),
            numpy.median(move_rates[here.any(axis=0)])
            / numpy.median(move_rates),
            ": discarded" if group in discarded else "",
        )
    if config.corner_plot_fname is not None:
        plot_main_chain(main_chain, labels, discarded, config)
    if not config.local_chains:
        return None
    rule, dropped_fractions = build_region_rule(
        main_chain,
        {
            "splits": grouping[2],
            "coarse_labels": grouping[1],
            "labels": labels,
            "discarded": discarded,
            "excursions": grouping[5],
        },
        config,
    )
    # From here on the labels are the regions: excursions in small regions
    # given to large ones (TEC-161).
    labels = rule.labels
    declare_converged(main_chain, labels, rule.small_regions, config)
    small_samples = resolve_small_groups(main_chain, labels, rule, config)[1]
    convergence = test_groups(main_chain, labels, rule.large_regions, config)
    target, reason = finish_target(
        main_chain, (labels, rule), (*convergence, small_samples), config
    )
    reason = check_dropped_mass(
        dropped_fractions, target.masses, reason, config
    )
    save_results(
        main_chain,
        (*grouping[:3], grouping[4]),
        rule,
        (target, convergence[0], reason),
        config,
    )
    write_parameters(
        config.postprocess_fname_pattern.format(tic_id=config.tic_id),
        get_parameter_summary(
            main_chain, (labels, rule), (target, convergence[0]), config
        ),
        config.convergence_quantiles,
    )
    return rule, target.masses, target.budget


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # It logs every step it saves.
    logging.getLogger("hacked_emcee_hdf5_backend").setLevel(logging.WARNING)
    main(parse_command_line())
