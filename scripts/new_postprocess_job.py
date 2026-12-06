#!/usr/bin/env python3

"""
Create the SLURM jobs that post-process the targets waiting for it.

The targets are those with status postprocess whose post-processing file is
missing, was written for a shorter chain, or ran with other review settings
(TEC-153, TEC-150). Each runs postprocess.py with its local chains through
launcher, a few at a time per node (``LAUNCHER_PPN`` in the SLURM template),
the targets of the order file first: the longest should start first, so that
they do not run alone at the end. When one finishes the next starts, so the
list may be longer than one job can process; a target left unfinished resumes
in the next job (local chains and bridge draws are kept in its
post-processing file).

Targets assigned to a sampling job that is running (a run moves its target
to postprocess early on and keeps writing its chain, TEC-157) get one
post-processing job per such sampling job, named like it, so that SLURM's
singleton dependency starts it only after the sampling job ends and
post-processing never reads a chain being written. A pending sampling job
needs no such guard: its runs refuse targets already at postprocess. All
the other targets go in one job named after ``postprocess``. Unlike
new_sampling.py, the jobs database is not changed.
"""

from datetime import datetime
from os import path
import re
import subprocess

import h5py
from sqlalchemy import select

from bui.db_interface import Session
from bui.select_ticids.data_model import (
    PostprocessRegionDecision,
    PostprocessSettings,
    get_ticid_select_tables,
    status_values,
)
from command_line_util import (
    add_slurm_config,
    create_parser,
    identify_hpc,
    tic_per_node,
)
from new_prepare_job import fill_template, read_tic_ids, write_file
from paths import launcher_fname, postprocess, samples, slurm_fname
from postprocess import parse_command_line as parse_postprocess_args


def parse_command_line():
    """Return the command line configuration."""

    parser = create_parser()
    parser.add_argument(
        "--review-table",
        default="sample_prsa",
        help="The BUI table of the reviewed TICs.",
    )
    parser.add_argument(
        "--order",
        default=None,
        help="A file listing TIC IDs (separated by whitespace) to process "
        "first, in this order, e.g. those expected to take longest; the other "
        "targets follow by TIC ID.",
    )
    parser.add_argument(
        "--hpc",
        choices=tic_per_node.keys(),
        default=identify_hpc(),
        help="The HPC system to create the job for (needs a "
        "launcher_postprocess_commands_template.txt in its slurm directory).",
    )
    parser.add_argument(
        "--nodes-per-job",
        type=int,
        default=2,
        help="How many nodes the job uses.",
    )
    parser.add_argument(
        "--job-name",
        default=datetime.now().strftime("%Y%m%d%H%M%S"),
        help="Identifies the job and its files (default: the current time).",
    )
    add_slurm_config(
        parser,
        request_priority=False,
        launcher_commands_fname=launcher_fname.replace(
            "launcher_commands_", "launcher_postprocess_commands_"
        ),
    )
    return parser.parse_args()


def get_chain_steps(fname):
    """Return the steps of a samples file's chain."""

    with h5py.File(fname, "r") as samples_file:
        return int(samples_file["mcmc"].attrs["iteration"])


def get_settings(tic_id, chain_steps, db_session, defaults):
    """
    Return the post-processing settings the review set for a target.

    Args:
        tic_id(int):    The target.

        chain_steps(int):    The chain's current length: only the region
            decisions about its post-processing apply.

        db_session:    An open session of the BUI database.

        defaults:    postprocess.py's default configuration.

    Returns:
        dict:    postprocess.py's settings by option name (as in its
        configuration and its file's provenance), the review's where set, its
        defaults otherwise.
    """

    row = db_session.get(PostprocessSettings, tic_id)

    def choose(value, option):
        """Return the review's value if set, else the default's."""

        return getattr(defaults, option) if value is None else value

    return {
        "extension_max_draws": choose(
            row and row.max_draws, "extension_max_draws"
        ),
        "extension_max_local_steps": choose(
            row and row.max_local_steps, "extension_max_local_steps"
        ),
        "convergence_max_error": choose(
            row and row.accepted_error, "convergence_max_error"
        ),
        "extension_main_margin": choose(
            row and row.main_margin, "extension_main_margin"
        ),
        "extension_local_margin": choose(
            row and row.local_margin, "extension_local_margin"
        ),
        "declared_converged_regions": sorted(
            db_session.scalars(
                select(PostprocessRegionDecision.region).where(
                    PostprocessRegionDecision.tic_id == tic_id,
                    PostprocessRegionDecision.action == "declare_converged",
                    PostprocessRegionDecision.chain_steps == chain_steps,
                )
            ).all()
        ),
    }


def is_due(
    tic_id,
    chain_steps,
    settings,
    defaults,
    verdict_settings=("convergence_max_error", "declared_converged_regions"),
):
    """
    Return whether a target needs post-processing.

    It does if it has no post-processing file, the file is for a shorter
    chain, or the settings recorded in it differ from ``settings`` (files
    from before the settings were recorded ran with ``defaults``). A
    converged run is compared only on ``verdict_settings``: the others (caps
    and margins) only steer the extensions of an unconverged run, which stop
    once it converges (TEC-147 comment of 2026-12-06 on the margins).
    """

    postprocess_fname = postprocess.format(tic_id=tic_id)
    if not path.exists(postprocess_fname):
        return True
    with h5py.File(postprocess_fname, "r") as results:
        provenance = dict(results.attrs)
    if provenance.get("chain_steps") != chain_steps:
        return True
    if provenance.get("converged"):
        settings = {
            name: value
            for name, value in settings.items()
            if name in verdict_settings
        }
    for name, value in settings.items():
        recorded = provenance.get(name, getattr(defaults, name))
        if name == "declared_converged_regions":
            recorded = sorted(int(region) for region in recorded)
        if recorded != value:
            return True
    return False


def get_options(settings, defaults):
    """Return the postprocess.py options for the settings off default."""

    options = []
    for name, value in settings.items():
        if value != getattr(defaults, name):
            options.append(f"--{name.replace('_', '-')}")
            options.extend(
                str(entry)
                for entry in (value if isinstance(value, list) else [value])
            )
    return " ".join(options)


def get_targets(config, target_status="postprocess"):
    """
    Return the targets to post-process, in the order to process them.

    Args:
        config:    The command line configuration (``review_table`` and
            ``order``).

        target_status(str):    The name of the status of the targets to
            post-process.

    Returns:
        [(int, str, tuple)]:    Each target's TIC, its postprocess.py
        options from the review's settings, and the sampling job it is
        assigned to, (job group, job), or None.

    Raises:
        FileNotFoundError:    If a target waiting for post-processing has no
            samples file.
    """

    # This is actually a class
    # pylint: disable=invalid-name
    SelectTable, _ = get_ticid_select_tables(
        config.review_table, must_exist=True
    )
    # pylint: enable=invalid-name
    defaults = parse_postprocess_args(["0"])
    pending = {}
    with Session.begin() as db_session:  # pylint: disable=no-member
        for tic_id, job_group, job_id in db_session.execute(
            select(
                SelectTable.id, SelectTable.job_group, SelectTable.job_id
            ).where(SelectTable.status == status_values[target_status])
        ).all():
            samples_fname = samples.format(tic_id=tic_id)
            if not path.exists(samples_fname):
                raise FileNotFoundError(
                    f"TIC {tic_id} has status {target_status} but no samples "
                    f"file {samples_fname}."
                )
            chain_steps = get_chain_steps(samples_fname)
            settings = get_settings(tic_id, chain_steps, db_session, defaults)
            if is_due(tic_id, chain_steps, settings, defaults):
                pending[tic_id] = (
                    get_options(settings, defaults),
                    None if job_group is None else (job_group, job_id),
                )
    first = [] if config.order is None else read_tic_ids(config.order)
    return [
        (tic_id, *pending[tic_id])
        for tic_id in first + sorted(set(pending).difference(first))
        if tic_id in pending
    ]


def write_job(targets, file_name, slurm_name, config):
    """
    Write one launcher job post-processing the given targets.

    Args:
        targets([(int, str)]):    Each target's TIC and its postprocess.py
            options, in the order to process them.

        file_name(str):    Distinguishes the job's files.

        slurm_name((str, str)):    The job group and job name the SLURM
            template makes the job's name of (``TESS_EBs_<group>_<name>``).

        config:    The command line configuration.

    Returns:
        str:    The SLURM file to submit.
    """

    commands_fname = config.launcher_commands_fname.format(
        hpc=config.hpc, job_name=file_name
    )
    write_file(
        commands_fname,
        "".join(
            fill_template(
                config.launcher_commands_fname.format(
                    hpc=config.hpc, job_name="template"
                ),
                {
                    "ticid": tic_id,
                    "num_parallel": config.num_parallel,
                    "extra_args": options,
                },
            )
            for tic_id, options in targets
        ),
    )
    job_fname = slurm_fname.format(
        hpc=config.hpc, mode="launcher", job_name=file_name
    )
    write_file(
        job_fname,
        fill_template(
            slurm_fname.format(
                hpc=config.hpc, mode="launcher", job_name="template"
            ),
            {
                # No more nodes than targets to fill them.
                "nodes_per_job": min(
                    config.nodes_per_job,
                    -(-len(targets) // tic_per_node[config.hpc]),
                ),
                "partition": config.partition,
                "time_limit": config.time_limit,
                "job_group": slurm_name[0],
                "job_name": slurm_name[1],
                "launcher_cmd": commands_fname,
            },
        ),
    )
    print(f"{len(targets)} targets in {commands_fname}.")
    return job_fname


def get_running_sampling_jobs(
    sampling_name=re.compile(r"TESS_EBs_(\d+)_(\d+)-(\d+)$"),
):
    """
    Return the sampling jobs of this user running here, as (group, job).

    Sampling jobs are named ``TESS_EBs_<group>_<group>-<job>`` (see
    slurm/<hpc>/launcher_template.slurm), as are the post-processing jobs of
    their targets.
    """

    running = set()
    for job_name in subprocess.run(
        ["squeue", "-h", "--me", "-t", "RUNNING", "-o", "%j"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.split():
        parsed = sampling_name.match(job_name)
        if parsed and parsed[1] == parsed[2]:
            running.add((int(parsed[1]), int(parsed[3])))
    return running


def main(config):
    """
    Create the launcher commands files and the SLURM files.

    The targets assigned to a running sampling job are post-processed by a
    job of their own, named like that sampling job
    (TESS_EBs_<group>_<group>-<job>) so that SLURM's singleton dependency
    never runs the two at the same time: their chains may still be written
    (TEC-157 comment of 2026-12-05). The other targets go in one job named
    after ``postprocess``.
    """

    targets = get_targets(config)
    if not targets:
        print("No targets to post-process.")
        return
    running = get_running_sampling_jobs()
    by_job = {}
    for tic_id, options, sampling_job in targets:
        by_job.setdefault(
            sampling_job if sampling_job in running else None, []
        ).append((tic_id, options))
    job_fnames = []
    for sampling_job, job_targets in sorted(
        by_job.items(), key=lambda item: (item[0] is None, item[0] or ())
    ):
        if sampling_job is None:
            file_name = f"postprocess-{config.job_name}"
            slurm_name = ("postprocess", config.job_name)
        else:
            sampling_name = f"{sampling_job[0]}-{sampling_job[1]}"
            file_name = f"postprocess-{config.job_name}-{sampling_name}"
            slurm_name = (str(sampling_job[0]), sampling_name)
        job_fnames.append(write_job(job_targets, file_name, slurm_name, config))
    print(
        "Submit with:\n" + "\n".join(f"sbatch {fname}" for fname in job_fnames)
    )


if __name__ == "__main__":
    main(parse_command_line())
