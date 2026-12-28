#!/usr/bin/env python3

"""Plots that can be used for selecting TESS objects."""

from argparse import Namespace
from base64 import b64encode
from io import BytesIO
from os import path, makedirs
from functools import partial
from traceback import print_exc, format_exc
from time import sleep
from itertools import count

import json
from multiprocessing import Pool
import subprocess
import matplotlib
from matplotlib import pyplot
from sqlalchemy import select, or_, and_
from configargparse import ArgumentParser, DefaultsFormatter
import numpy
from numpy.random import randint, seed
import h5py

from general_purpose_python_modules.multiprocessing_util import (
    setup_process_map,
)

from visualize import main as visualize
from mcmc_sampling import default_logging_format
from paths import (
    results_dir,
    postprocess as postprocess_fname_template,
    samples as samples_fname_template,
    render_dir as default_render_dir,
)
from corner_plot import plot_main_chain
from exclude_data import exclude_data
from main_chain import MainChain
from postprocess import parse_command_line as parse_postprocess_args
from postprocess_figure import (
    draw_results,
    get_corner_expressions,
    get_parameter_summary,
)
from postprocess_results import read_results

# False positive
# pylint: disable=import-error
from bui.db_interface import Session

# pylint: enable=import-error
from bui.select_ticids.data_model import get_ticid_select_tables

matplotlib.use("Agg")


def plot_tic(config, fname):
    """Plot or encode lightcurve (and possibly models) with given config."""

    for plot_type in ["lightcurve", "convergence"]:
        plot_attr = getattr(config, f"plot_{plot_type}", None)
        if plot_attr is not None:
            break
    assert plot_attr is not None
    # False positive
    # pylint: disable=possibly-used-before-assignment
    if fname is None:
        png_stream = BytesIO()
        plot_attr[0] = (png_stream, "png")
    else:
        plot_attr[0] = fname
        if not path.exists(path.dirname(fname)):
            makedirs(path.dirname(fname))
    # pylint: enable=possibly-used-before-assignment

    # An existing plot is kept only if drawn after its samples file last
    # changed: chains of running jobs keep growing between renders.
    samples_fname = getattr(config, "samples_fname", None)
    if (
        fname is None
        or not path.exists(fname)
        or (
            samples_fname is not None
            and path.getmtime(samples_fname) > path.getmtime(fname)
        )
    ):
        # pylint: enable=possibly-used-before-assignment

        for retry in count():
            try:
                visualize(config)
                break
            except MemoryError:
                if retry == 10:
                    return ""
                wait = randint(60)
                print(
                    "Plotting error:\n"
                    + format_exc()
                    + f"\nWaiting {wait}s and retrying!"
                )
                sleep(wait)
            except:  # pylint: disable=bare-except
                print(f"Error while plotting {config.tic_id}:\n{format_exc()}")
                return ""

    if fname is None:
        return b64encode(png_stream.getvalue()).decode("utf-8")

    with open(fname, "rb") as plotf:
        return b64encode(plotf.read()).decode("utf-8")


def lightcurve(tic_id, fname=None):
    """Plot the lightcurves available for the given TIC."""

    return plot_tic(
        Namespace(
            tic_id=tic_id,
            plot_lightcurve=[
                None,
                "[[full, full],"
                " [folded, folded],"
                " [zoom_odd, zoom_even],"
                " [sed, zoom_masked]]",
            ],
            remove_lc_trend="moving_median",
            data_on_top=False,
            samples_fname=samples_fname_template.format(tic_id=tic_id),
        ),
        fname,
    )


def starting(tic_id, fname=None):
    """Plot the initial walker models for the given TIC."""

    samples_fname = samples_fname_template.format(tic_id=tic_id)
    chain_name = None
    with h5py.File(samples_fname, "r") as samples_file:
        for candidate_name in ("prelim_mcmc_0", "mcmc"):
            if candidate_name in samples_file:
                chain_name = candidate_name
                break
    if chain_name is None:
        return None

    return plot_tic(
        Namespace(
            tic_id=tic_id,
            plot_lightcurve=[
                None,
                "[[full, full],"
                " [folded, folded],"
                " [zoom_odd, zoom_even],"
                " [sed, zoom_masked]]",
            ],
            remove_lc_trend="moving_median",
            show_model_with_lc=["-1"],
            data_on_top=True,
            samples_fname=samples_fname,
            chain_name=chain_name,
            burn_in=-1,
            thin=1,
            #            sample_condition=(
            #                "(bls_porb - 5 * bls_duration < per) & "
            #                "(per < bls_porb + 5 * bls_duration)"
            #            ),
        ),
        fname,
    )


def best(tic_id, fname=None, *, show_lstsq=False):
    """
    Plot the best fit model on top of the lightcurve and SED.

    With ``show_lstsq``, the least-squares refinement of the best sample is
    drawn too, highlighted (see `maximized()`).
    """

    return plot_tic(
        Namespace(
            tic_id=tic_id,
            remove_lc_trend="moving_median",
            plot_lightcurve=[
                None,
                "[[full,         full,        zoom_primary],"
                " [folded,       folded,      zoom_secondary],"
                " [folded_diff,  folded_diff, sed]]",
            ],
            show_model_with_lc=["top1"],
            show_lstsq=show_lstsq,
            data_on_top=False,
            samples_fname=samples_fname_template.format(tic_id=tic_id),
            chain_name="mcmc",
            burn_in=0,
            thin=1,
            sample_condition=None,
            eclipse_model_only="OOE" in exclude_data.get(tic_id, []),
        ),
        fname,
    )


def maximized(tic_id, fname=None):
    """
    Plot the maximum-likelihood model with the best sample, as `best()`.

    The highest log-probability sample of the chain is refined by the
    least-squares fit (`chain_analysis.get_lstsq()`, starting from its
    physical parameters, so chains from older parametrizations work too), and
    the maximized model is drawn highlighted, with the best sample. A
    maximized model much better than any sample means the chain has not
    reached the mode; one that still misfits the data, a model problem.
    """

    return best(tic_id, fname, show_lstsq=True)


def corner(tic_id, fname):
    """
    Draw the corner plot of the samples of each group, colored by group.

    The groups are those of the target's post-processing (the labels in its
    post-processing file, with its burn-in, thinning and seed). The samples of
    a group with a local chain are read from the post-processing file, with
    the main chain's positions in gray; the others from the samples file (see
    `corner_plot.plot_main_chain()`).
    Groups that are not regions were discarded. Only rendered to a file; an
    existing plot is kept if drawn after the post-processing file last
    changed.

    Returns:
        str:    The figure as base64-encoded PNG.

    Raises:
        RuntimeError:    If the chain grew since it was post-processed.
    """

    results_fname = postprocess_fname_template.format(tic_id=tic_id)
    if not (
        path.exists(fname)
        and path.getmtime(fname) > path.getmtime(results_fname)
    ):
        results = read_results(results_fname)
        provenance = results["provenance"]
        labels = results["labels"]
        config = parse_postprocess_args(
            [
                str(tic_id),
                "--burn-in",
                str(provenance["burn_in"]),
                "--thin",
                str(provenance["thin"]),
                "--seed",
                str(provenance["seed"]),
                "--samples-fname-pattern",
                samples_fname_template,
                "--postprocess-fname-pattern",
                postprocess_fname_template,
                "--corner-plot-fname",
                fname,
            ]
            # The quantities of the convergence figure only.
            + [
                f"--chain-expression={expression}"
                for expression in get_corner_expressions()
            ]
        )
        main_chain = MainChain(config)
        if main_chain.backend.iteration != provenance["chain_steps"]:
            raise RuntimeError(
                f"TIC {tic_id}: the chain has {main_chain.backend.iteration} "
                f"steps, but was post-processed at {provenance['chain_steps']}"
                ": post-process again."
            )
        makedirs(path.dirname(fname), exist_ok=True)
        plot_main_chain(
            main_chain,
            labels,
            set(numpy.unique(labels).tolist()).difference(results["regions"]),
            config,
            results,
        )
    with open(fname, "rb") as plot_file:
        return b64encode(plot_file.read()).decode("utf-8")


def convergence(tic_id, fname=None):
    """
    Draw the post-processing review figure of a target (TEC-150).

    It is drawn from the target's post-processing file alone (see
    `postprocess_figure.draw_results()`). When rendering to a file, the
    parameter summary of the combined posterior (see
    `postprocess_figure.get_parameter_summary()`) is saved next to it, as
    ``<plot name>_parameters.json``. An existing plot is kept if drawn after
    the post-processing file last changed.

    Returns:
        str:    The figure as base64-encoded PNG.
    """

    results_fname = postprocess_fname_template.format(tic_id=tic_id)
    if (
        fname is not None
        and path.exists(fname)
        and path.getmtime(fname) > path.getmtime(results_fname)
    ):
        with open(fname, "rb") as plot_file:
            return b64encode(plot_file.read()).decode("utf-8")
    results = read_results(results_fname)
    figure = draw_results(results)
    png_stream = BytesIO()
    figure.savefig(png_stream, format="png")
    pyplot.close(figure)
    if fname is not None:
        makedirs(path.dirname(fname), exist_ok=True)
        # The summary first: the plot's time marks both as up to date.
        with open(
            path.splitext(fname)[0] + "_parameters.json",
            "w",
            encoding="utf-8",
        ) as summary_file:
            json.dump(get_parameter_summary(results), summary_file, indent=4)
        with open(fname, "wb") as plot_file:
            plot_file.write(png_stream.getvalue())
    return b64encode(png_stream.getvalue()).decode("utf-8")


def ooe_var_removal(tic_id, fname=None):
    """Create plot to show the detrending that removes all OOE variability."""

    return plot_tic(
        Namespace(
            tic_id=tic_id,
            plot_lightcurve=[
                None,
                "[[full, full, full],"
                " [folded, folded, folded],"
                " [zoom_odd, zoom_even, zoom_masked]]",
            ],
            remove_lc_trend="ooe_variability",
            data_on_top=False,
            show_lc_detrending=True,
            highlight_first_model=False,
            samples_fname="",
        ),
        fname,
    )


def render_one(tic_id, tablename, plot_func, render_dir, samples_template):
    """Render the lightcurve for a single TIC ID."""

    globals()["samples_fname_template"] = samples_template
    print(
        f"Rendering {plot_func.__name__} for {tic_id} from {tablename} "
        f"to {render_dir}"
    )
    seed()
    # That's the whole point
    # pylint: disable=no-member
    # This is actually a class
    # pylint: disable=invalid-name
    Rendered = get_ticid_select_tables(tablename)[1]
    # pylint: enable=no-member
    # pylint: enable=invalid-name

    try:
        if plot_func(tic_id, path.join(render_dir, f"tess{tic_id}.png")):
            # False positivie
            # pylint: disable=no-member
            with Session.begin() as db_session:
                # pylint: enable=no-member
                # set_rendered() already has a row for a plot that existed.
                db_session.merge(Rendered(id=tic_id, plot=plot_func.__name__))
    # The point is to avoid crashes at all costs
    # pylint: disable=bare-except
    except:
        print_exc()
    # pylint: enable=bare-except
    print("Finished rendering ", tic_id)


def get_tics_to_render(config):
    """Select from DB the TIC IDs for which plots should be generated."""

    def get_job_clause(job_str):
        """Return SQL condition to match the given job."""

        job_group, job_id = job_str.split(":")
        job_group = int(job_group)
        if job_id:
            job_id = int(job_id)
            return and_(
                SelectTICIDs.job_group  # pylint: disable=no-member
                == job_group,
                SelectTICIDs.job_id == job_id,  # pylint: disable=no-member
            )
        return SelectTICIDs.job_group == job_group  # pylint: disable=no-member

    # That's the whole point
    # pylint: disable=no-member
    # This is actually a class
    # pylint: disable=invalid-name
    SelectTICIDs, RenderedTable = get_ticid_select_tables(
        config.table_name,
        plot_dirs=(config.plot_dir.format(config=config),),
        refresh_rendered=True,
    )
    # pylint: enable=no-member
    # pylint: enable=invalid-name

    if config.manual_tics is not None:
        return config.manual_tics

    selection = select(SelectTICIDs.id).join(
        RenderedTable,
        and_(
            SelectTICIDs.id == RenderedTable.id,
            RenderedTable.plot == config.plot_type,
        ),
        isouter=True,
    )
    if config.limit_to_statuses:
        selection = selection.where(
            SelectTICIDs.status.in_(  # pylint: disable=no-member
                config.limit_to_statuses
            )
        )
    if config.limit_to_jobs:
        selection = selection.where(
            or_(*[get_job_clause(job_str) for job_str in config.limit_to_jobs])
        )
    if config.skip_rendered:
        selection = selection.where(
            RenderedTable.id == None  # pylint: disable=singleton-comparison
        )

    with Session.begin() as db_session:  # pylint: disable=no-member
        # pylint: enable=no-member
        tic_id_list = list(
            db_session.execute(
                selection.order_by(SelectTICIDs.id)  # pylint: disable=no-member
            ).scalars()
        )[config.start :]

    if config.plot_type in ["convergence", "corner"]:
        # Drawn from the post-processing file (and the corner plot from the
        # samples file too).
        tic_id_list = [
            tic_id
            for tic_id in tic_id_list
            if path.exists(postprocess_fname_template.format(tic_id=tic_id))
            and (
                config.plot_type == "convergence"
                or path.exists(
                    config.samples_fname_template.format(tic_id=tic_id)
                )
            )
        ]
        print(f"{len(tic_id_list)} TICs with post-processing results")
    elif config.plot_type in ["starting", "best", "maximized"]:
        sample_fnames = [
            config.samples_fname_template.format(tic_id=tic_id)
            for tic_id in tic_id_list
        ]
        if config.auto_download:
            download_samples(sample_fnames)
        print(
            f"Restricting {len(tic_id_list)} TIC IDs to existing samples files."
        )
        tic_id_list = [
            tic_id
            for tic_id in tic_id_list
            if path.exists(config.samples_fname_template.format(tic_id=tic_id))
        ]
        print(f"{len(tic_id_list)} surviving TICs")

    if config.count is not None:
        return tic_id_list[: config.count]

    return tic_id_list


def render_all_plots(config):
    """Render the lightcurves plots for a list of TIC IDs for faster review."""

    tic_id_list = get_tics_to_render(config)
    print(f"Rendering {len(tic_id_list)} plots for {config.table_name}.")

    render_func = partial(
        render_one,
        tablename=config.table_name,
        plot_func=globals()[config.plot_type],
        render_dir=config.plot_dir.format(config=config),
        samples_template=config.samples_fname_template,
    )

    if config.num_parallel > 1:
        with Pool(
            min(config.num_parallel, len(tic_id_list)),
            initializer=setup_process_map,
            initargs=[vars(config)],
            maxtasksperchild=1,
        ) as pool:
            pool.map(render_func, tic_id_list, chunksize=1)
    else:
        for tic_id in tic_id_list:
            render_func(tic_id)


def download_samples(fnames):
    """Download the given files from juno and vista."""

    destination = {path.dirname(f) for f in fnames}
    assert (
        len(destination) == 1
    ), "Downloading only supported for files in single directory"
    destination = destination.pop()

    if not path.exists(destination):
        makedirs(destination)

    for source in [
        "kxp174430@juno:/scratch/juno/kxp174430/TESS_EBs/juno/samples/",
        "vista.tacc.utexas.edu:/scratch/05392/kpenev/TESS_EBs/vista/samples/",
    ]:
        fnames = [f for f in fnames if not path.exists(f)]
        if not fnames:
            break
        rsync_list_fname = path.join(destination, "need_samples.txt")
        with open(rsync_list_fname, "w", encoding="utf-8") as rsync_list:
            rsync_list.write("\n".join([path.basename(f) for f in fnames]))
        print(
            f"Attempting to download {len(fnames)} samples files from {source}."
        )
        subprocess.run(
            [
                "rsync",
                "--files-from",
                rsync_list_fname,
                source,
                destination,
                "-avz",
                "--progress",
                "--ignore-missing-args",
            ],
            check=True,
        )


def parse_command_line():
    """Return th ecommand line configuration."""

    parser = ArgumentParser(
        description=__doc__,
        default_config_files=["render_plots.cfg"],
        args_for_writing_out_config_file=["--generate-config-file"],
        args_for_setting_config_path=["--config-file", "-c"],
        formatter_class=DefaultsFormatter,
        ignore_unknown_config_file_keys=False,
    )
    parser.add_argument("plot_type", help="The type of plot to render")
    parser.add_argument(
        "--samples-fname-template",
        default=samples_fname_template,
        help="The template for the samples file name.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="The starting index within the ordered TIC ID list to process.",
    )
    parser.add_argument(
        "--count", type=int, default=None, help="How many plots to generate."
    )
    parser.add_argument(
        "--table-name",
        default="prsa_ebs",
        help="The name of the database table to get TIC IDs to plot.",
    )
    parser.add_argument(
        "--num-parallel",
        type=int,
        help="The number of parallel processes to use.",
        default=16,
    )
    parser.add_argument(
        "--manual-tics",
        type=int,
        nargs="+",
        default=None,
        help="If given, render plots for exactly these TIC IDs.",
    )
    parser.add_argument(
        "--limit-to-statuses",
        nargs="+",
        default=False,
        help="Only render objects that have one of the specified statuses.",
    )
    parser.add_argument(
        "--limit-to-jobs",
        metavar="JOBGRP:[JOB]",
        nargs="+",
        default=False,
        help="Only render objects sampled in the given jobs specified as "
        "{job group}:{job}. Omit job to select all jobs from a group.",
    )
    parser.add_argument(
        "--skip-rendered",
        action="store_true",
        help="If passed, only attempts to plot TICs which are not flagged as "
        "rendered.",
    )
    parser.add_argument(
        "--plot-dir",
        default=path.join(
            default_render_dir, "{config.table_name}", "{config.plot_type}"
        ),
        help="Directory where to save the plot files.",
    )
    parser.add_argument(
        "--fname-datetime-format",
        default="%Y%m%d%H%M%S",
        help="How to format date and time as part of filenames (e.g. when "
        "creating output files for multiprocessing.",
    )
    parser.add_argument(
        "--std-out-err-fname",
        default=path.join(
            results_dir,
            "logs",
            "render_{table_name}_{start}_{count}_{now!s}_{pid:d}.outerr",
        ),
        help="Filename to redirect worker process stdout and stderr to during "
        "multiprocessing. Should include at least `{pid:d}` (worker process "
        "id) substitution to avoid mangling, but may also include `{tic_id:d}`"
        " and `{now}` (approximate date and time the process started).",
    )
    parser.add_argument(
        "--logging-fname",
        default=path.join(
            results_dir,
            "logs",
            "render_{table_name}_{start}_{count}_{now!s}_{pid:d}.log",
        ),
        help="Filename for log mesasges from sampling. See "
        "``--std-out-err-fname`` for possible substitutions.",
    )
    parser.add_argument(
        "--logging-verbosity",
        "--verbosity",
        choices=["debug", "info", "warning", "error", "critical"],
        default="info",
        help="The lowest importance level of logging messages to issue.",
    )
    parser.add_argument(
        "--logging-datetime-format",
        default=None,
        help="How to format date and time as part of filenames (e.g. when "
        "creating output files for multiprocessing.",
    )
    parser.add_argument(
        "--logging-message-format",
        "--logging-format",
        "--log-fmt",
        default=default_logging_format,
        help="How to format logging messages. See python logging module "
        "documentation for details.",
    )
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="If passed, rsync from juno and vista is automatically triggeresd "
        "for any TIC that is missing samples file.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    render_all_plots(parse_command_line())
