#!/usr/bin/env python3

"""
Create a SLURM job that post-processes the targets waiting for it.

The targets are those with status postprocess whose post-processing file is
missing or was written for a shorter chain (TEC-153). Each runs postprocess.py
with its local chains through launcher, a few at a time per node
(``LAUNCHER_PPN`` in the SLURM template), the targets of the order file first:
the longest should start first, so that they do not run alone at the end.
When one finishes the next starts, so the list may be longer than one job can
process; a target left unfinished resumes in the next job (local chains and
bridge draws are kept in its post-processing file). The job is named after
``postprocess``, never after a sampling job, so SLURM's singleton dependency
does not make the two wait for each other. Unlike new_sampling.py, the jobs
database is not changed.
"""

from datetime import datetime
from os import path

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


def is_due(tic_id, chain_steps, settings, defaults):
    """
    Return whether a target needs post-processing.

    It does if it has no post-processing file, the file is for a shorter
    chain, or the settings recorded in it differ from ``settings`` (files
    from before the settings were recorded ran with ``defaults``).
    """

    postprocess_fname = postprocess.format(tic_id=tic_id)
    if not path.exists(postprocess_fname):
        return True
    with h5py.File(postprocess_fname, "r") as results:
        provenance = dict(results.attrs)
    if provenance.get("chain_steps") != chain_steps:
        return True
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
        [(int, str)]:    Each target's TIC and its postprocess.py options
        from the review's settings.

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
        for tic_id in db_session.scalars(
            select(SelectTable.id).where(
                SelectTable.status == status_values[target_status]
            )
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
                pending[tic_id] = get_options(settings, defaults)
    first = [] if config.order is None else read_tic_ids(config.order)
    return [
        (tic_id, pending[tic_id])
        for tic_id in first + sorted(set(pending).difference(first))
        if tic_id in pending
    ]


def main(config):
    """Create the launcher commands file and the SLURM file."""

    targets = get_targets(config)
    if not targets:
        print("No targets to post-process.")
        return
    job_name = f"postprocess-{config.job_name}"
    commands_fname = config.launcher_commands_fname.format(
        hpc=config.hpc, job_name=job_name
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
        hpc=config.hpc, mode="launcher", job_name=job_name
    )
    write_file(
        job_fname,
        fill_template(
            slurm_fname.format(
                hpc=config.hpc, mode="launcher", job_name="template"
            ),
            {
                "nodes_per_job": config.nodes_per_job,
                "partition": config.partition,
                "job_group": "postprocess",
                "job_name": config.job_name,
                "launcher_cmd": commands_fname,
            },
        ),
    )
    print(
        f"{len(targets)} targets to post-process in {commands_fname}.\n"
        f"Submit with: sbatch {job_fname}"
    )


if __name__ == "__main__":
    main(parse_command_line())
