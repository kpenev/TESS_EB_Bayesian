"""
The corner plot of the groups of a post-processed chain, colored by group.

It shows the samples the release draws from: the main chain's positions in the
groups it samples, the local chain's samples in the others.
"""

from corner import corner
from matplotlib import pyplot
from matplotlib.lines import Line2D
import numpy
import pandas

from chain_analysis import get_chain_expressions
from hacked_emcee_hdf5_backend import HDFBackend
from postprocess_figure import group_colors
from postprocess_results import get_extra_discards
from sample_params import SampleParams
from walker_groups import is_large

# Of the main chain's positions in groups with a local chain.
main_chain_color = "darkgray"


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


def plot_samples(figure, samples, max_points, seed, **kwargs):
    """
    Add one set of samples to a corner plot.

    Args:
        figure:    The corner plot so far (None to start one).

        samples(pandas.DataFrame):    The quantities to plot, one row per
            sample.

        max_points(int):    Plot this many of them at random if there are
            more.

        seed(int):    Seed of that choice.

        kwargs:    Passed to `corner.corner()`.

    Returns:
        matplotlib.figure.Figure:    The corner plot.
    """

    indices = numpy.arange(len(samples))
    if indices.size > max_points:
        indices = numpy.random.default_rng(seed).choice(
            indices, max_points, replace=False
        )
    # corner refuses fewer samples than dimensions; repeated positions leave
    # the plot unchanged (the histograms are rescaled).
    if indices.size <= len(samples.columns):
        indices = numpy.tile(indices, len(samples.columns) // indices.size + 1)
    return corner(
        samples.iloc[indices].to_numpy(),
        fig=figure,
        labels=list(samples.columns),
        plot_density=False,
        plot_contours=False,
        # Keeps the axis labels clear of the (rotated) tick labels.
        labelpad=0.3,
        max_n_ticks=4,
        **kwargs,
    )


def plot_groups(labels, plot_data, ranges, notes, config):
    """
    Save a corner plot of the samples of each group, colored by group.

    Each group gets its own color: its samples as points (at most
    ``config.corner_max_points`` of them; slightly larger and less transparent
    for the main chain's positions in small groups, see
    `walker_groups.is_large()`) and histograms each scaled to a maximum of 1
    (see `rescale_histograms()`). The samples of a group with a local chain are
    the local chain's; the main chain's positions in it are small gray points
    on top (a tenth as many), without histograms. The legend gives each group's
    fraction of the main chain's positions.

    Args:
        labels(array):    The group of each position, shape (steps,
            walkers).

        plot_data(dict):    The quantities to plot (pandas.DataFrame): under
            None at each position, in the order of ``labels.flatten()``; under
            the group, those of each local chain's samples.

        ranges:    The range of each column (see `get_plot_ranges()`).

        notes(dict):    Text to add to the legend entries of groups.

        config:    The command line configuration (``corner_plot_fname``,
            ``corner_max_points``, ``group_min_large_walkers``, ``seed`` and
            ``tic_id``).
    """

    flat_labels = labels.flatten()
    limits = numpy.array(
        [get_plot_ranges(samples, ranges) for samples in plot_data.values()]
    )
    # Wide enough for every chain.
    limits = list(zip(limits[..., 0].min(axis=0), limits[..., 1].max(axis=0)))
    figure = None
    legend_handles = []
    for group in numpy.unique(flat_labels).tolist():
        in_group = flat_labels == group
        samples = plot_data.get(group, plot_data[None][in_group])
        style = (
            {"alpha": 0.2, "ms": 1.0}
            if group in plot_data
            or is_large(labels == group, config.group_min_large_walkers)
            else {"alpha": 0.6, "ms": 1.5}
        )
        # The groups' colors of the review figure (wrap around).
        color = group_colors[group % len(group_colors)]
        figure = plot_samples(
            figure,
            samples,
            config.corner_max_points,
            config.seed,
            range=limits,
            color=color,
            data_kwargs=style,
            hist_kwargs={"color": color},
        )
        num_walkers = (labels == group).any(axis=0).sum()
        legend_handles.append(
            Line2D(
                [],
                [],
                color=color,
                label=f"group {group}: {in_group.mean():.3f} of positions, "
                f"{num_walkers} walkers{notes.get(group, '')}",
            )
        )
    # Last, on top of all groups: few and small, so as not to hide them.
    for group in plot_data:
        if group is not None:
            figure = plot_samples(
                figure,
                plot_data[None][flat_labels == group],
                config.corner_max_points // 10,
                config.seed,
                range=limits,
                color=main_chain_color,
                data_kwargs={"alpha": 0.8, "ms": 1.0},
                hist_kwargs={"visible": False},
            )
    if len(plot_data) > 1:
        legend_handles.append(
            Line2D(
                [],
                [],
                color=main_chain_color,
                marker=".",
                linestyle="",
                label="main chain in groups with a local chain",
            )
        )
    rescale_histograms(figure, len(limits))
    # Wider gaps than corner's (every call resets them): tick labels of
    # neighbouring panels do not overlap, and the axis labels moved out by
    # labelpad fit in the margins.
    figure.subplots_adjust(left=0.12, bottom=0.12, wspace=0.15, hspace=0.15)
    figure.legend(handles=legend_handles, loc="upper right")
    pyplot.savefig(config.corner_plot_fname.format(tic_id=config.tic_id))
    pyplot.close(figure)


def get_plot_data(blobs, log_prob, min_log_prob, config):
    """
    Return the quantities to plot of one chain's samples.

    Args:
        blobs(array):    The blobs of the samples, shape (..., parameters).

        log_prob(array):    Their log-probabilities.

        min_log_prob(float):    Subtracted from the log-probabilities.

        config:    The command line configuration (``chain_expression``).

    Returns:
        (pandas.DataFrame, list):    See
        `chain_analysis.get_chain_expressions()`.
    """

    plot_data = pandas.DataFrame(
        blobs.reshape(-1, blobs.shape[-1]), columns=SampleParams._fields
    )
    plot_data.insert(0, "logprob", log_prob.flatten() - min_log_prob)
    return get_chain_expressions(plot_data, config.chain_expression)


def read_local_samples(attributes, extra_discard, fname, max_samples):
    """
    Return samples of a region's local chain, from where the release starts.

    Args:
        attributes(dict):    The region's attributes (see
            `postprocess_results.read_results()`).

        extra_discard(int):    The steps to skip beyond the chain's discard
            (see `postprocess_results.get_extra_discards()`).

        fname(str):    The post-processing file.

        max_samples(int):    The chain is thinned to about this many samples
            if it has more, so that long chains take little memory.

    Returns:
        (array, array):    The blobs and log-probabilities, shape (steps,
        walkers, ...).
    """

    backend = HDFBackend(fname, name=attributes["local_chain"], read_only=True)
    discard = int(attributes["local_chain_attrs"]["discard"] + extra_discard)
    num_samples = (backend.iteration - discard) * backend.shape[0]
    selection = {
        "discard": discard,
        "thin": max(1, num_samples // max_samples),
    }
    return backend.get_blobs(**selection), backend.get_log_prob(**selection)


def plot_main_chain(main_chain, labels, discarded, config, results=None):
    """
    Make the corner plot of the groups of the main chain's positions.

    Args:
        main_chain(MainChain):    The main chain.

        labels(array):    The group of each position of its last steps, shape
            (steps, walkers). Only those are plotted.

        discarded(set):    The discarded groups.

        config:    The command line configuration (see `plot_groups()`).

        results(dict or None):    The post-processing results (see
            `postprocess_results.read_results()`), to show each region's
            weight and the samples of the regions' local chains; None (before
            there are any) shows only the main chain.
    """

    log_prob = main_chain.log_prob[-labels.shape[0] :]
    min_log_prob = log_prob[numpy.isfinite(log_prob)].min()
    plot_data = {}
    plot_data[None], ranges = get_plot_data(
        main_chain.backend.get_blobs(discard=config.burn_in, thin=config.thin)[
            -labels.shape[0] :
        ],
        log_prob,
        min_log_prob,
        config,
    )
    notes = dict.fromkeys(discarded, " (discarded)")
    if results is not None:
        extra_discards = get_extra_discards(results["quantile_parts"])
        for region, attributes in results["regions"].items():
            notes[region] = f", weight {attributes['weight']:.3g}"
            if "local_chain" not in attributes:
                continue
            notes[region] += ", local chain shown"
            plot_data[region] = get_plot_data(
                *read_local_samples(
                    attributes,
                    extra_discards.get(region, 0),
                    config.postprocess_fname_pattern.format(
                        tic_id=config.tic_id
                    ),
                    config.corner_max_points,
                ),
                min_log_prob,
                config,
            )[0]
    plot_groups(labels, plot_data, ranges, notes, config)
