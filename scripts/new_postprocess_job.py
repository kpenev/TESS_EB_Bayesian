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
from bui.select_ticids.data_model import get_ticid_select_tables, status_names
from command_line_util import (
    add_slurm_config,
    create_parser,
    identify_hpc,
    tic_per_node,
)
from new_prepare_job import fill_template, read_tic_ids, write_file
from paths import launcher_fname, postprocess, samples, slurm_fname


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


def is_up_to_date(tic_id):
    """
    Return whether a target's post-processing is up to date.

    It is if the post-processing file was written for the chain's current
    length.

    Raises:
        FileNotFoundError:    If the target has no samples file.
    """

    samples_fname = samples.format(tic_id=tic_id)
    if not path.exists(samples_fname):
        raise FileNotFoundError(
            f"TIC {tic_id} has status postprocess but no samples file "
            f"{samples_fname}."
        )
    postprocess_fname = postprocess.format(tic_id=tic_id)
    if not path.exists(postprocess_fname):
        return False
    with h5py.File(postprocess_fname, "r") as results:
        done_steps = results.attrs.get("chain_steps")
    return done_steps == get_chain_steps(samples_fname)


def get_targets(config, status_name="postprocess"):
    """Return the targets to post-process, in the order to process them."""

    # This is actually a class
    # pylint: disable=invalid-name
    SelectTable, _ = get_ticid_select_tables(
        config.review_table, must_exist=True
    )
    # pylint: enable=invalid-name
    status = next(
        value for value, name in status_names.items() if name == status_name
    )
    with Session.begin() as db_session:  # pylint: disable=no-member
        waiting = db_session.scalars(
            select(SelectTable.id).where(SelectTable.status == status)
        ).all()
    pending = {tic_id for tic_id in waiting if not is_up_to_date(tic_id)}
    first = [] if config.order is None else read_tic_ids(config.order)
    return [tic_id for tic_id in first if tic_id in pending] + sorted(
        pending.difference(first)
    )


def main(config):
    """Create the launcher commands file and the SLURM file."""

    tic_ids = get_targets(config)
    if not tic_ids:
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
                {"ticid": tic_id, "num_parallel": config.num_parallel},
            )
            for tic_id in tic_ids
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
        f"{len(tic_ids)} targets to post-process in {commands_fname}.\n"
        f"Submit with: sbatch {job_fname}"
    )


if __name__ == "__main__":
    main(parse_command_line())
