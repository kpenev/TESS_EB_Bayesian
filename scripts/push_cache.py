#!/usr/bin/env python3

"""
Send what the sampling host needs to sample the given targets.

First copies each target's light curves with their complete markers (the
preparation machine's, synchronized here) and its prepared samples file
(``paths.samples_seeded``; one already on the host is not replaced). Then
takes a consistent copy of this machine's likelihood cache, copies it to the
sampling host (by default Juno) with rsync, and runs merge_cache.py there:
the BLS, SED and exclusion rows of the given targets replace the host's,
except for targets the host has assigned to a sampling job (they may be
being sampled), which, like all other targets, are compared with this
machine's instead of being changed (see merge_cache.py). The targets are
those given on the
command line or, by default, those with status *sample* in the BUI review
table.

Needs passwordless ssh to the host, and on it a checkout of this repository
with merge_cache.py and a Python environment able to run it.

Exit status: merge_cache.py's on the host (0 if all compared targets match, 3
if some differ), or 1 if a step failed before.
"""

from argparse import ArgumentParser
import logging
from os import chdir, path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from sqlalchemy import select

from bui.db_interface import Session
from bui.select_ticids.data_model import get_ticid_select_tables
from download_lcs import get_complete_lightcurve_files
from merge_cache import save_copy
from paths import results_dir, samples_seeded

_logger = logging.getLogger(__name__)

# The BUI statuses of targets to sample: sample (from the prepared walkers)
# and changed_likelihood (from the prepared walkers, after data exclusions or
# SED settings changed in the review).
sample_statuses = (4, 5)


def parse_command_line():
    """Return the command line configuration."""

    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "tic_ids",
        nargs="*",
        type=int,
        help="The targets to send (default: those with status sample in "
        "--review-table).",
    )
    parser.add_argument(
        "--review-table",
        default="sample_prsa",
        help="The BUI table of the reviewed TICs (default: %(default)s).",
    )
    add_host_arguments(parser)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Copy the cache to the host, but only check and compare there.",
    )
    return parser.parse_args()


def add_host_arguments(parser):
    """Add the options locating the sampling host and its repository."""

    parser.add_argument(
        "--host",
        default="kxp174430@juno",
        help="The sampling host, as given to ssh (default: %(default)s).",
    )
    parser.add_argument(
        "--remote-repository",
        default="projects/git/TESS_EB_Bayesian",
        help="The repository on the host, absolute or relative to the home "
        "directory (default: %(default)s).",
    )
    parser.add_argument(
        "--remote-python",
        default="conda run --no-capture-output -n py314 python3",
        help="The Python command on the host (default: %(default)s).",
    )


def get_sample_tic_ids(review_table):
    """Return the TICs with a status to sample in the BUI review table."""

    select_table, _ = get_ticid_select_tables(review_table, must_exist=True)
    with Session() as db_session:  # pylint: disable=not-callable
        return sorted(
            db_session.scalars(
                select(select_table.id).where(
                    select_table.status.in_(sample_statuses)
                )
            )
        )


def get_lightcurve_files(tic_ids):
    """
    Return the light-curve files of the targets and their complete markers.

    The light curves here are the preparation machine's (synchronized from
    it); see `download_lcs.get_complete_lightcurve_files()`.

    Raises:
        RuntimeError:    If a target's light curves are not all here (e.g.
            still arriving from the preparation machine): the host would
            then download its own from MAST.
    """

    files = []
    for tic_id in tic_ids:
        tic_files = get_complete_lightcurve_files(tic_id)
        if tic_files is None:
            raise RuntimeError(
                f"The light curves of TIC {tic_id} are not all here."
            )
        files.extend(tic_files)
    return files


def get_seeded_samples_files(tic_ids):
    """
    Return the targets' prepared samples files, relative to the results dir.

    Raises:
        RuntimeError:    If a target has no prepared samples file here.
    """

    files = [
        path.relpath(samples_seeded.format(tic_id=tic_id), results_dir)
        for tic_id in tic_ids
    ]
    missing = [
        fname
        for fname in files
        if not path.exists(path.join(results_dir, fname))
    ]
    if missing:
        raise RuntimeError(f"No prepared samples files here: {missing}")
    return files


def get_remote_real_paths(remote_paths, config):
    """
    Return the real paths on the host of the given paths, links resolved.

    The paths are absolute or relative to the home directory on the host. All
    but the last component of each must exist there.
    """

    real_paths = subprocess.run(
        [
            "ssh",
            config.host,
            shlex.join(["readlink", "-f", "--", *remote_paths]),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    if len(real_paths) != len(remote_paths):
        raise RuntimeError(
            f"Resolving {remote_paths!r} on {config.host} gave {real_paths!r}."
        )
    return real_paths


def push_files(files, local_root, remote_subdir, config, *, extra_args=()):
    """
    Copy files, given relative to a local directory, to the host.

    They go to the same relative paths under ``remote_subdir`` of the host's
    repository. Each file copied is listed (new or replaced). The top-level
    directories of the files there may be links to other directories: the
    files are copied into the directories the links point to. rsync itself
    no longer writes through links on the host, even with --keep-dirlinks
    (the builds patched in 2026-12 refuse to), so a link further down the
    paths fails the copy.
    """

    files_by_top_dir = {}
    for fname in files:
        top_dir, _, rest = path.normpath(fname).partition("/")
        if not rest:
            top_dir, rest = "", fname
        files_by_top_dir.setdefault(top_dir, []).append(rest)
    destinations = get_remote_real_paths(
        [
            path.normpath(
                path.join(config.remote_repository, remote_subdir, top_dir)
            )
            for top_dir in files_by_top_dir
        ],
        config,
    )
    with TemporaryDirectory() as temp_dir:
        list_fname = path.join(temp_dir, "files.txt")
        for (top_dir, top_files), destination in zip(
            files_by_top_dir.items(), destinations
        ):
            with open(list_fname, "w", encoding="ascii") as list_file:
                list_file.write("\n".join(top_files) + "\n")
            _logger.info(
                "Copying %d files from %s to %s:%s",
                len(top_files),
                path.join(local_root, top_dir),
                config.host,
                destination,
            )
            subprocess.run(
                ["rsync", "-a", "--itemize-changes"]
                + list(extra_args)
                + (["--dry-run"] if config.dry_run else [])
                + [
                    f"--files-from={list_fname}",
                    path.join(local_root, top_dir, ""),
                    f"{config.host}:{destination}/",
                ],
                check=True,
            )


def push(config, tic_ids=()):
    """
    Send the targets' data to the host and merge their cache rows there.

    Args:
        config:    The host options (`add_host_arguments()`), ``review_table``
            and ``dry_run``.

        tic_ids:    The targets to send; by default those with a status to
            sample in the review table.

    Returns:
        int:    merge_cache.py's exit status on the host (0 if all compared
            targets match, 3 if some differ), or 1 if there was nothing to
            send.
    """

    # The light-curve paths are relative to this directory.
    chdir(path.dirname(path.abspath(__file__)))
    tic_ids = tic_ids or get_sample_tic_ids(config.review_table)
    if not tic_ids:
        _logger.error("No targets to send.")
        return 1
    _logger.info("Sending %d targets: %s", len(tic_ids), tic_ids)
    # Light curves and walkers first, so the host never has a target's cache
    # rows without its data. A prepared samples file already on the host is
    # kept: it is identical, or the host has a newer preparation to sort out.
    push_files(get_lightcurve_files(tic_ids), ".", "scripts", config)
    push_files(
        get_seeded_samples_files(tic_ids),
        results_dir,
        "results",
        config,
        extra_args=["--ignore-existing"],
    )
    remote_incoming = path.join(
        config.remote_repository, "data", "incoming_mcmc_cache.sqlite"
    )
    with TemporaryDirectory() as temp_dir:
        snapshot = save_copy(path.join(temp_dir, "mcmc_cache.sqlite"))
        subprocess.run(
            ["rsync", "-az", snapshot, f"{config.host}:{remote_incoming}"],
            check=True,
        )
    merge_command = shlex.join(
        [
            *shlex.split(config.remote_python),
            "merge_cache.py",
            path.join("..", "data", "incoming_mcmc_cache.sqlite"),
            *map(str, tic_ids),
        ]
        + (["--dry-run"] if config.dry_run else [])
    )
    remote_command = (
        f"cd {shlex.quote(path.join(config.remote_repository, 'scripts'))} "
        f"&& {merge_command}"
    )
    _logger.info("Running on %s: %s", config.host, remote_command)
    return subprocess.run(
        ["ssh", config.host, remote_command], check=False
    ).returncode


def main(config):
    """Send the given targets' data, or those to sample."""

    return push(config, config.tic_ids)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main(parse_command_line()))
