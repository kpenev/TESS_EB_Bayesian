"""
The post-processing part of a sync with the sampling host (sync_jobs.py).

Downloads the samples and post-processing files of the targets to
post-process, records the post-processing verdicts in postprocess_prsa, and
starts rendering the review panels in the background.
"""

from datetime import datetime
from glob import glob
import os
from os import path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy
from sqlalchemy import delete

from bui.db_interface import Session
from bui.select_ticids.data_model import (
    PostprocessRegionDecision,
    PostprocessSettings,
    clear_skip_review,
    get_ticid_select_tables,
    status_values,
)
from bui.select_ticids.path_util import get_render_dir
from paths import postprocess, results_dir, samples, stale_archive

scripts_dir = path.dirname(path.abspath(__file__))


def download_files(pattern, tic_ids, config, description):
    """
    Download one kind of file of the given targets from the host.

    Args:
        pattern(str):    The file name here, with ``{tic_id}`` substituted
            (see paths.py); the host's is at the same place relative to its
            repository.

        tic_ids([int]):    The targets.

        config:    The command line configuration (host settings and
            ``dry_run``: only list what would be downloaded).

        description(str):    What the files are, for the messages.

    Returns:
        (int, [str], [str]):    The exit status of rsync, the names of the
        files transferred, and those missing on the host (and here).

    Raises:
        RuntimeError:    If the directory here does not exist (on both
            machines it is a link to storage outside the repository).
    """

    destination = path.dirname(pattern)
    if not path.isdir(destination):
        raise RuntimeError(
            f"No directory {destination} for the {description}: link it to "
            "storage outside the repository."
        )
    source = path.join(
        config.remote_repository,
        path.relpath(destination, path.dirname(scripts_dir)),
    )
    fnames = [
        path.basename(pattern.format(tic_id=tic_id)) for tic_id in tic_ids
    ]
    with TemporaryDirectory() as temp_dir:
        list_fname = path.join(temp_dir, "to_download.txt")
        with open(list_fname, "w", encoding="ascii") as list_file:
            list_file.write("".join(fname + "\n" for fname in fnames))
        # Trailing slashes: both directories may be links. Itemized lines end
        # with the name of each file transferred.
        result = subprocess.run(
            [
                "rsync",
                "-a",
                "--itemize-changes",
                "--ignore-missing-args",
                *(["--dry-run"] if config.dry_run else []),
                f"--files-from={list_fname}",
                f"{config.host}:{source}/",
                destination + "/",
            ],
            check=False,
            stdout=subprocess.PIPE,
            text=True,
        )
    transferred = {
        line.split()[-1] for line in result.stdout.splitlines()
    } & set(fnames)
    missing = [
        fname
        for fname in fnames
        if fname not in transferred
        and not path.exists(path.join(destination, fname))
    ]
    print(
        f"{description.capitalize()} "
        f"{'to download' if config.dry_run else 'downloaded'}: "
        f"{len(transferred)}, missing on the host: {len(missing)}."
    )
    for fname in sorted(transferred):
        print(f"   {'would download' if config.dry_run else 'got'} {fname}")
    if result.returncode:
        print(
            f"Downloading the {description} failed (exit {result.returncode})."
        )
    return result.returncode, sorted(transferred), missing


def check_postprocess_files(fnames):
    """
    Remove post-processing files copied while they were being written.

    A file is written to during post-processing (local chains, draws), so a
    copy may be inconsistent; one that cannot be read, or has no results yet
    (``stop_reason``), is removed and reported, and the next sync copies it
    again.

    Args:
        fnames([str]):    The names of the files downloaded (in the
            directory of paths.postprocess).

    Returns:
        [str]:    The names of the files kept.
    """

    kept = []
    for fname in fnames:
        full_fname = path.join(path.dirname(postprocess), fname)
        try:
            with h5py.File(full_fname, "r") as results:
                if "stop_reason" not in results.attrs:
                    raise KeyError("no results yet")
            kept.append(fname)
        except (OSError, KeyError) as error:
            os.remove(full_fname)
            print(
                f"   removed {fname}: copied while being written, or before "
                f"its first results ({error}); the next sync copies it again."
            )
    return kept


def read_results_attrs(tic_ids):
    """
    Return the results attributes of the targets' post-processing files here.

    They identify the results (verdict, chain length, code version and
    settings): a rerun changes at least the chain length or a setting, while
    a copy made while a rerun writes the file still holds the old results.

    Args:
        tic_ids([int]):    The targets.

    Returns:
        dict:    {TIC: {attribute: value as a list or scalar}} for the
        targets whose file here is readable and has results.
    """

    found = {}
    for tic_id in tic_ids:
        try:
            with h5py.File(postprocess.format(tic_id=tic_id), "r") as results:
                if "stop_reason" in results.attrs:
                    found[tic_id] = {
                        name: numpy.asarray(value).tolist()
                        for name, value in results.attrs.items()
                    }
        except OSError:
            continue
    return found


def record_verdicts(tic_ids, dry_run):
    """
    Fill the verdict columns of postprocess_prsa from the files here.

    For each target with a post-processing file here, its row (created if
    missing) gets the file's ``chain_steps``, ``stop_reason``,
    ``converged`` and ``git_hash``; the settings columns are left alone. A
    new verdict also deletes the target's region decisions made for another
    chain length (postprocess_prsa_regions): its regions were numbered anew
    (TEC-147 comment of 2026-12-05).

    Args:
        tic_ids([int]):    The targets.

        dry_run(bool):    Only count the rows that would change.

    Returns:
        [int]:    The targets whose verdict changed (or would change).
    """

    changed = []
    stale_decisions = 0
    with Session.begin() as session:  # pylint: disable=no-member
        for tic_id in tic_ids:
            fname = postprocess.format(tic_id=tic_id)
            if not path.exists(fname):
                continue
            with h5py.File(fname, "r") as results:
                if "stop_reason" not in results.attrs:
                    # Still being post-processed here (results are written
                    # last): its verdict comes at a later sync.
                    print(f"   no results yet in {path.basename(fname)}")
                    continue
                verdict = {
                    "chain_steps": int(results.attrs["chain_steps"]),
                    "stop_reason": str(results.attrs["stop_reason"]),
                    "converged": bool(results.attrs["converged"]),
                    "git_hash": str(results.attrs["git_hash"]),
                }
            row = session.get(PostprocessSettings, tic_id)
            if row is not None and all(
                getattr(row, name) == value for name, value in verdict.items()
            ):
                continue
            changed.append(tic_id)
            if dry_run:
                continue
            if row is None:
                row = PostprocessSettings(id=tic_id)
                session.add(row)
            for name, value in verdict.items():
                setattr(row, name, value)
            stale_decisions += session.execute(
                delete(PostprocessRegionDecision).where(
                    PostprocessRegionDecision.tic_id == tic_id,
                    PostprocessRegionDecision.chain_steps
                    != verdict["chain_steps"],
                )
            ).rowcount
    print(
        f"Post-processing verdicts {'to record' if dry_run else 'recorded'}: "
        f"{len(changed)}; region decisions for other chain lengths deleted: "
        f"{stale_decisions}."
    )
    return changed


def get_new_results(tic_ids, before, fnames, dry_run):
    """
    Record the verdicts and return the targets with new results.

    New results are to be reviewed again, even if the review was disabled
    while they were pending: a file from the host with other results than the
    copy here had (not one copied while a rerun writes it, which still holds
    the old results), or a changed verdict (which also catches files
    post-processed here).

    Args:
        tic_ids([int]):    The targets.

        before(dict):    The results attributes of their files here before
            the download (see `read_results_attrs()`).

        fnames([str]):    The names of the post-processing files downloaded
            and kept (to download, in a dry run).

        dry_run(bool):    Nothing was downloaded: every file to download
            counts, and verdicts are only compared.

    Returns:
        set:    The targets with new results.
    """

    transferred = [
        tic_id
        for tic_id in tic_ids
        if path.basename(postprocess.format(tic_id=tic_id)) in fnames
    ]
    after = {} if dry_run else read_results_attrs(transferred)
    return set(record_verdicts(tic_ids, dry_run)).union(
        tic_id
        for tic_id in transferred
        if dry_run or after.get(tic_id) != before.get(tic_id)
    )


_review_plot_types = ("convergence", "corner")


def get_review_panels(tic_id, review_table):
    """Return the files of the target's post-processing review panels."""

    return [
        fname
        for plot_type in _review_plot_types
        for fname in glob(
            path.join(
                get_render_dir(review_table, plot_type), f"tess{tic_id}[._]*"
            )
        )
    ]


def get_stale_results(tic_ids, held_back, review_table):
    """
    Return the targets whose post-processing results here are stale, and why.

    Results are stale if the target is held back (its chain or its
    post-processing file may still change on the host), or if they are for
    another chain length than the samples file here. A target without a
    post-processing file here but with review panels (e.g. a half-written
    copy of a rerun was removed) is stale too (TEC-162 comment of
    2026-12-15).

    Args:
        tic_ids([int]):    The targets to post-process.

        held_back(set):    The targets not downloaded now (see
            sync_jobs.get_held_back()).

        review_table(str):    The review table whose panels to look for.

    Returns:
        dict:    Why the results of each stale target are stale, by TIC.
    """

    stale = {}
    for tic_id in tic_ids:
        results_fname = postprocess.format(tic_id=tic_id)
        if not path.exists(results_fname):
            if get_review_panels(tic_id, review_table):
                stale[tic_id] = "no results file here, but review panels"
            continue
        if tic_id in held_back:
            stale[tic_id] = "held back: its files may still change on the host"
            continue
        samples_fname = samples.format(tic_id=tic_id)
        if not path.exists(samples_fname):
            stale[tic_id] = "no samples file here"
            continue
        with h5py.File(results_fname, "r") as results:
            results_steps = results.attrs.get("chain_steps")
        with h5py.File(samples_fname, "r") as samples_file:
            chain_steps = int(samples_file["mcmc"].attrs["iteration"])
        if results_steps != chain_steps:
            stale[tic_id] = (
                f"results for {results_steps} steps, the chain has "
                f"{chain_steps}"
            )
    return stale


def archive_stale(tic_ids, held_back, config):
    """
    Move stale post-processing results and their panels out of the review.

    The post-processing file (if any) of each target with stale results (see
    `get_stale_results()`), its convergence and corner panels and the
    convergence page's parameter summary move to ``paths.stale_archive``
    (same layout as the results directory; a later copy overwrites an
    earlier one), and the panels' rows of the rendered table are deleted, so
    the target is not reviewed on them (the review lists a target to
    post-process only with a convergence panel). The best-fit panel, drawn
    from the samples file, is left alone. A later sync that does not hold the
    target back downloads its results again (TEC-162 comment of 2026-12-14).

    Args:
        tic_ids([int]):    The targets to post-process.

        held_back(set):    See `get_stale_results()`.

        config:    The command line configuration (``review_table`` and
            ``dry_run``: only list them).

    Raises:
        RuntimeError:    If the archive directory does not exist (it is to be
            a link to a data disk, like the other large result directories).
    """

    stale = get_stale_results(tic_ids, held_back, config.review_table)
    print(
        "Stale post-processing results "
        f"{'to move' if config.dry_run else 'moved'} to {stale_archive}: "
        f"{len(stale)} targets."
    )
    for tic_id, why in sorted(stale.items()):
        print(f"   TIC {tic_id}: {why}")
    if config.dry_run or not stale:
        return
    if not path.isdir(stale_archive):
        raise RuntimeError(
            f"The stale archive {stale_archive!r} does not exist: make it a "
            "link to a directory on the data disk."
        )
    for tic_id in stale:
        sources = get_review_panels(tic_id, config.review_table)
        if path.exists(postprocess.format(tic_id=tic_id)):
            sources.append(postprocess.format(tic_id=tic_id))
        for source in sources:
            destination = path.join(
                stale_archive, path.relpath(source, results_dir)
            )
            os.makedirs(path.dirname(destination), exist_ok=True)
            shutil.move(source, destination)
    # pylint: disable=invalid-name
    _, RenderedTable = get_ticid_select_tables(
        config.review_table, must_exist=True
    )
    # pylint: enable=invalid-name
    with Session.begin() as session:  # pylint: disable=no-member
        session.execute(
            delete(RenderedTable).where(
                RenderedTable.id.in_(list(stale)),
                RenderedTable.plot.in_(_review_plot_types),
            )
        )


def download_to_postprocess(
    statuses, config, held_back=frozenset(), target_status="postprocess"
):
    """
    Download the samples and post-processing files of the targets to
    post-process from the host.

    Args:
        statuses(dict):    The merged statuses, {TIC: status}.

        config:    The command line configuration (host settings and
            ``dry_run``: only list what would be downloaded).

        held_back(set):    Targets not to download now (their chains may
            still be written; see sync_jobs.get_held_back()).

        target_status(str):    The name of the status of the targets whose
            files to download.

    Returns:
        int:    The exit status of the first rsync that failed, else 0.
    """

    waiting = [
        tic_id
        for tic_id, status in sorted(statuses.items())
        if status == status_values[target_status]
    ]
    tic_ids = [tic_id for tic_id in waiting if tic_id not in held_back]
    print(
        f"Targets to {target_status}: {len(waiting)}, of which "
        f"{len(waiting) - len(tic_ids)} are held back (in a running sampling "
        "job)."
    )
    samples_status, _, missing = download_files(
        samples, tic_ids, config, "samples files"
    )
    for fname in missing:
        print(f"   missing on {config.host}: {fname}")
    before = read_results_attrs(tic_ids)
    # Missing post-processing files are those not post-processed yet.
    results_status, fnames, _ = download_files(
        postprocess, tic_ids, config, "post-processing files"
    )
    if not config.dry_run:
        fnames = check_postprocess_files(fnames)
    new_results = get_new_results(tic_ids, before, fnames, config.dry_run)
    print(
        f"Review {'to re-enable' if config.dry_run else 're-enabled'} for the "
        f"new results of {len(new_results)} targets."
    )
    if not config.dry_run:
        for tic_id in sorted(new_results):
            clear_skip_review(tic_id)
    archive_stale(waiting, held_back, config)
    return samples_status or results_status


def get_stale_renders(tic_ids, review_table):
    """
    Return the targets with a review panel missing or older than its source.

    The best-fit panel is drawn from the samples file, the convergence and
    corner panels from the post-processing file (only if there is one).
    """

    stale = []
    for tic_id in tic_ids:
        sources = {"best": samples.format(tic_id=tic_id)}
        results_fname = postprocess.format(tic_id=tic_id)
        if path.exists(results_fname):
            sources["convergence"] = sources["corner"] = results_fname
        for plot_type, source in sources.items():
            plot_fname = path.join(
                get_render_dir(review_table, plot_type), f"tess{tic_id}.png"
            )
            if path.exists(source) and (
                not path.exists(plot_fname)
                or path.getmtime(plot_fname) < path.getmtime(source)
            ):
                stale.append(tic_id)
                break
    return stale


def launch_render(
    statuses,
    config,
    target_status="postprocess",
    num_parallel=(("best", 4), ("convergence", 8), ("corner", 4)),
):
    """
    Render the review panels of the targets to post-process in the background.

    If any of their panels is missing or out of date, bui/select_ticids/
    plots.py renders each plot type in turn for all targets with the status
    (it skips panels newer than their sources), in a detached process that
    outlives the sync, logging to results/logs/. Nothing is started while an
    earlier background render still runs: the next sync renders the rest.

    Args:
        statuses(dict):    The merged statuses, {TIC: status}.

        config:    The command line configuration (``review_table``,
            ``dry_run``, ``no_render``).

        target_status(str):    The name of the status of the targets to
            render.

        num_parallel(tuple):    The plot types in rendering order, each with
            its number of processes (the corner plots read the chains, so
            fewer at a time).
    """

    status = status_values[target_status]
    stale = get_stale_renders(
        [tic_id for tic_id, value in statuses.items() if value == status],
        config.review_table,
    )
    print(f"Targets with review panels to render: {len(stale)}.")
    if not stale or config.dry_run or config.no_render:
        return
    pid_fname = path.join(results_dir, "logs", "render_postprocessed.pid")
    if path.exists(pid_fname):
        with open(pid_fname, encoding="ascii") as pid_file:
            pid = int(pid_file.read())
        if path.exists(f"/proc/{pid}"):
            print(
                f"A background render (process {pid}) is still running; the "
                "next sync renders the rest."
            )
            return
    commands = "; ".join(
        shlex.join(
            [
                sys.executable,
                path.join(scripts_dir, "bui", "select_ticids", "plots.py"),
                plot_type,
                "--table-name",
                config.review_table,
                "--limit-to-statuses",
                str(status),
                "--num-parallel",
                str(processes),
            ]
        )
        for plot_type, processes in num_parallel
    )
    log_fname = path.join(
        results_dir,
        "logs",
        f"render_postprocessed_{datetime.now().strftime('%Y%m%d%H%M%S')}.log",
    )
    with open(log_fname, "w", encoding="utf-8") as log_file:
        # pylint: disable=consider-using-with
        process = subprocess.Popen(
            ["bash", "-c", commands],
            cwd=scripts_dir,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        # pylint: enable=consider-using-with
    with open(pid_fname, "w", encoding="ascii") as pid_file:
        pid_file.write(str(process.pid))
    print(
        f"Rendering the review panels in the background (process "
        f"{process.pid}, log {log_fname})."
    )
