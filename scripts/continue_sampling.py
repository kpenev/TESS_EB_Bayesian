#!/usr/bin/env python3

"""Use templates to make fully funcional slurm files."""

import os

import h5py
from sqlalchemy import select

from command_line_util import (
    identify_hpc,
    create_parser,
    add_slurm_config,
    tic_per_node,
)
from paths import samples as samples_fname
from new_sampling import (
    check_seeded_samples,
    copy_seeded_samples,
    get_file_makers,
    get_priority_tics,
)

# False positive
# pylint: disable=import-error
from bui.db_interface import Session

# pylint: enable=import-error
from bui.select_ticids.data_model import (
    JobGroup,
    get_ticid_select_tables,
    status_values,
)


def parse_command_line():
    """Return the command line configuration."""

    this_hpc = identify_hpc()

    with Session.begin() as db_session:  # pylint: disable=no-member
        select_groups = select(JobGroup.id)
        if this_hpc is not None:
            select_groups = select_groups.filter_by(hpc=this_hpc)
        job_groups = db_session.scalars(select_groups).all()

    parser = create_parser()
    parser.add_argument(
        "job_group",
        choices=[str(g) for g in job_groups],
        help="Which job group should be continued.",
    )
    parser.add_argument(
        "--job-id",
        type=int,
        default=None,
        help="Allows filling up only a single job in a group.",
    )
    add_slurm_config(parser)
    parser.add_argument(
        "--continue-status",
        type=int,
        default=4,
        help="The status of the tics for which sampling should continue "
        "(default: sample). Passed directly to mcmc_sampling.py, which "
        "accepts only tics with this status or one of "
        "--changed-likelihood-statuses.",
    )
    parser.add_argument(
        "--changed-likelihood-statuses",
        type=int,
        default=[5],
        nargs="+",
        help="The status(es) assigned to the tics for which the likelihood has "
        "changed since the last sampling run (default: changed_likelihood). "
        "Passed directly to mcmc_sampling.py.",
    )
    parser.add_argument(
        "--submit-jobs",
        default=False,
        action="store_true",
        help="If passed, and the script is running on a cluster, the generated "
        "jobs are automatically submitted.",
    )
    parser.add_argument(
        "--ignore-git-hash",
        action="store_true",
        help="If specified the current git hash is not checked against what is "
        "in the file.",
    )
    parser.add_argument(
        "--update-git-hash",
        action="store_true",
        help="If specified the current git hash relpaces what is in the file.",
    )
    parser.add_argument(
        "--add-nodes-per-job",
        type=int,
        default=0,
        help="Set a new number of nodes for each job in the given job group.",
    )
    parser.add_argument(
        "--fill-partial-jobs",
        action="store_true",
        help="If passed, jobs are not expected to already contain the correct "
        "number of tics. Instead they should contain no more than that. Extra "
        "TIC IDs will be selected for sampling to fill any missing slots.",
    )
    parser.add_argument(
        "--drop-postprocess",
        action="store_true",
        help="Update jobs even if some of their targets are waiting for "
        "post-processing and its review (status postprocess): they leave "
        "their job like targets of any other status not to sample. By "
        "default such jobs are refused, so a target sent back to sampling "
        "after its review keeps its slot (TEC-163).",
    )
    parser.add_argument(
        "--add-jobs",
        type=int,
        default=0,
        help="Add this many jobs to the group, filled with TICs waiting to be "
        "sampled, and create only their job files (existing jobs are left as "
        "they are). Fails without changes if fewer TICs are waiting than the "
        "new jobs need.",
    )
    config = parser.parse_args()
    if config.add_jobs and (
        config.job_id is not None or config.add_nodes_per_job
    ):
        parser.error(
            "--add-jobs creates new jobs only, so it cannot be combined with "
            "--job-id or --add-nodes-per-job."
        )
    return config


def get_saved_iterations(tic_id):
    """Return how many steps a target's chain has (0 if it has no chain)."""

    fname = samples_fname.format(tic_id=tic_id)
    if not os.path.exists(fname):
        return 0
    with h5py.File(fname, "r") as samples_file:
        return int(samples_file["mcmc"].attrs["iteration"])


def get_pending_tics(
    config, SelectTICTable, db_session  # pylint: disable=invalid-name
):
    """
    Return the targets waiting to be sampled, in the order to fill slots.

    Targets in ``--priority-tic-file`` come first. Otherwise, and within
    each of the two parts, the targets with the longest chains come first
    (by the steps saved in their samples files; none counts as 0), then by
    TIC ID.

    Returns:
        list:    The waiting targets' entries in the review table.
    """

    select_pending = select(SelectTICTable).filter_by(
        job_group=None, job_id=None
    )
    pending = db_session.scalars(
        select_pending.where(
            SelectTICTable.status.in_(  # pylint: disable=no-member
                [config.continue_status] + config.changed_likelihood_statuses
            )
        )
    ).all()
    saved_iterations = {
        entry.id: get_saved_iterations(entry.id) for entry in pending
    }
    pending = sorted(
        pending, key=lambda entry: (-saved_iterations[entry.id], entry.id)
    )

    if config.priority_tic_file:
        priority_tics = get_priority_tics(config.priority_tic_file)
        print(f"Pending: {pending!r}")
        return [entry for entry in pending if entry.id in priority_tics] + [
            entry for entry in pending if entry.id not in priority_tics
        ]
    return pending


def plan_job(
    *,
    job,
    config,
    SelectTICTable,  # pylint: disable=invalid-name
    db_session,
):
    """
    Return a job's targets and the slots to fill, changing nothing.

    Args:
        job((int, int)):    The job group and job.

        config:    The command line configuration.

        SelectTICTable:    The review table's class.

        db_session:    The open database session.

    Returns:
        (list, list):    The job's entries in the review table (None for an
        empty slot), and the indices of the slots whose target is no longer
        to be sampled or that are empty.
    """

    group_id, job_id = job
    job_entries = db_session.scalars(
        select(SelectTICTable).filter_by(job_group=group_id, job_id=job_id)
    ).all()
    expected_num_tics = config.nodes_per_job * tic_per_node[config.hpc]

    if config.fill_partial_jobs or config.add_nodes_per_job or config.add_jobs:
        assert len(job_entries) <= expected_num_tics, (
            f"Got {len(job_entries)} TICS instead of {expected_num_tics} or "
            f"fewer entries for job group {group_id}, job {job_id} on "
            f"{config.hpc}"
        )
        job_entries.extend((expected_num_tics - len(job_entries)) * [None])
    else:
        assert len(job_entries) == expected_num_tics, (
            f"Got {len(job_entries)} instead of {expected_num_tics} entries for"
            f" job group {group_id}, job {job_id} on {config.hpc}"
        )
    return job_entries, [
        index
        for index, entry in enumerate(job_entries)
        if entry is None
        or not (
            entry.status == config.continue_status
            or entry.status in config.changed_likelihood_statuses
        )
    ]


def check_postprocess(plans, group_id, config):
    """
    Refuse to update jobs holding targets that wait for post-processing.

    Such a target (status postprocess) is often sent back to sampling after
    its review; updating its job now would give its slot to another target
    (TEC-163). ``--drop-postprocess`` lets them leave their jobs instead.

    Args:
        plans(dict):    The planned jobs by job ID (see `plan_job()`).

        group_id(int):    The job group.

        config:    The command line configuration.

    Raises:
        ValueError:    If a planned job holds such a target and
            ``--drop-postprocess`` was not given.
    """

    if config.drop_postprocess:
        return
    waiting = {
        job_id: sorted(
            entry.id
            for entry in job_entries
            if entry is not None
            and entry.status == status_values["postprocess"]
        )
        for job_id, (job_entries, _) in plans.items()
    }
    waiting = {job_id: tics for job_id, tics in waiting.items() if tics}
    if waiting:
        raise ValueError(
            "Targets waiting for post-processing and its review would leave "
            "their jobs: "
            + "; ".join(
                f"job {group_id}-{job_id}: {tics}"
                for job_id, tics in sorted(waiting.items())
            )
            + ". Review them first, or pass --drop-postprocess. Nothing was "
            "changed."
        )


def write_job(*, plan, job, make_file, pending, write_suffix):
    """
    Fill a planned job's slots and write its files under temporary names.

    The targets no longer to be sampled leave the job, and waiting targets
    take their slots (in the database session, committed later).

    Args:
        plan((list, list)):    The job's entries and slots to fill (see
            `plan_job()`).

        job((int, int)):    The job group and job.

        make_file(dict):    The job group's file makers (see
            `new_sampling.get_file_makers()`; they also provide the status
            arguments and other options).

        pending(list):    The targets waiting to be sampled, in order; those
            used are removed.

        write_suffix(str):    Appended to the names of the files written.

    Returns:
        (list, list):    The files written, as (temporary, final) name pairs,
        and the TICs added to the job.
    """

    job_entries, to_fill = plan
    group_id, job_id = job
    substitutions = []
    added_tic_ids = []
    for index, entry in enumerate(job_entries):
        if index in to_fill:
            if entry is not None:
                entry.job_id = None
                entry.job_group = None
            entry = pending.pop(0)
            entry.job_group = group_id
            entry.job_id = job_id
            added_tic_ids.append(entry.id)
        substitutions.append({"job_id": job_id, "ticid": entry.id})
    launcher_cmd = make_file["launcher_cmd"](
        substitutions, write_suffix=write_suffix
    )
    slurm_file = make_file["slurm"](
        [{"job_id": job_id, "launcher_cmd": launcher_cmd}],
        write_suffix=write_suffix,
    )
    return [
        (launcher_cmd + write_suffix, launcher_cmd),
        (slurm_file + write_suffix, slurm_file),
    ], added_tic_ids


def stage_updates(config, db_session, write_suffix, results):
    """
    Plan the group's jobs, change the session and write the job files.

    Args:
        config:    The command line configuration.

        db_session:    The open database session (committed by the caller).

        write_suffix(str):    Appended to the names of the files written.

        results((list, list)):    The files written, as (temporary, final)
            name pairs, and the TICs added, appended to as they happen (so
            the caller can remove the files after a failure).

    Raises:
        ValueError:    If there are not enough targets waiting to fill the
            slots, before anything is written.
    """

    job_group = db_session.scalar(
        select(JobGroup).filter_by(id=config.job_group)
    )
    if config.add_nodes_per_job:
        job_group.nodes_per_job += config.add_nodes_per_job
    # This is actually a class
    # pylint: disable=invalid-name
    SelectTICTable = get_ticid_select_tables(
        job_group.select_tic_table, must_exist=True
    )[0]
    # pylint: enable=invalid-name
    config.hpc = job_group.hpc
    config.nodes_per_job = job_group.nodes_per_job
    pending_tics = get_pending_tics(config, SelectTICTable, db_session)

    job_ids = range(job_group.num_jobs)
    if config.add_jobs:
        job_ids = range(
            job_group.num_jobs, job_group.num_jobs + config.add_jobs
        )
        job_group.num_jobs += config.add_jobs
    plans = {
        job_id: plan_job(
            job=(job_group.id, job_id),
            config=config,
            SelectTICTable=SelectTICTable,
            db_session=db_session,
        )
        for job_id in job_ids
        if config.job_id is None or job_id == config.job_id
    }
    check_postprocess(plans, job_group.id, config)
    needed = sum(len(to_fill) for _, to_fill in plans.values())
    if needed > len(pending_tics):
        raise ValueError(
            f"{needed} job slot(s) of job group {job_group.id} need a target "
            f"to sample, but only {len(pending_tics)} are waiting: nothing "
            "was changed."
        )
    check_seeded_samples([entry.id for entry in pending_tics[:needed]])
    make_file = get_file_makers(job_group, config)
    for job_id, plan in plans.items():
        files, added = write_job(
            plan=plan,
            job=(job_group.id, job_id),
            make_file=make_file,
            pending=pending_tics,
            write_suffix=write_suffix,
        )
        results[0].extend(files)
        results[1].extend(added)


def update_job_group(config, write_suffix=".new"):
    """
    Update the job files for the given group as needed.

    The database and the job files stay consistent: every job is planned
    first, and if a job holds a target waiting for post-processing (see
    `check_postprocess()`), there are not enough targets waiting to fill the
    slots of the targets no longer to be sampled, or a target to add has no
    prepared samples file (or already a chain), nothing is changed. Otherwise
    the job files are written under temporary names, the database changes
    are committed, and only then are the files renamed into place and the
    added targets' chains started from their prepared walkers. A failure
    before the commit removes the temporary files.

    Args:
        config:    The command line configuration.

        write_suffix(str):    Appended to the job files' names until the
            database changes are committed.
    """

    written = []
    added_tic_ids = []
    try:
        with Session.begin() as db_session:  # pylint: disable=no-member
            stage_updates(
                config, db_session, write_suffix, (written, added_tic_ids)
            )
    except BaseException:
        for temporary_fname, _ in written:
            if os.path.exists(temporary_fname):
                os.remove(temporary_fname)
        raise
    for temporary_fname, final_fname in written:
        os.replace(temporary_fname, final_fname)
    copy_seeded_samples(added_tic_ids)
    print(
        f"Updated {len(written) // 2} job(s); added {len(added_tic_ids)} "
        "target(s)."
    )


if __name__ == "__main__":
    update_job_group(parse_command_line())
