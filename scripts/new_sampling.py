"""Create a new group of sampling jobs and fill it."""

import os
import shutil

from sqlalchemy import update, select

from bui.db_interface import Session
from bui.select_ticids.data_model import (
    JobGroup,
    get_ticid_select_tables,
    status_values,
)
from paths import slurm_fname, samples, samples_seeded
from command_line_util import (
    create_parser,
    identify_hpc,
    tic_per_node,
    add_slurm_config,
)


def parse_command_line():
    """Return the command line configuration."""

    this_hpc = identify_hpc()

    parser = create_parser()
    parser.add_argument(
        "tic_table",
        help="Create slurm scripts for sampling the selected TIC identifiers in"
        " the given table. If the number is not divisible by how many a given "
        "HPC node can handle, the last job file will have fewer.",
    )
    parser.add_argument(
        "--hpc",
        choices=tic_per_node.keys(),
        default=this_hpc,
        help="The HPC system to create the slurm scripts for.",
    )
    parser.add_argument(
        "--nodes-per-job",
        type=int,
        default=None,
        metavar="NNODES",
        help="Enable the use of launcher to allocate multiple nodes per job. "
        "If not specified, a non-launcher slurm file is created.",
    )
    parser.add_argument(
        "--num-jobs",
        type=int,
        default=None,
        metavar="NJOBS",
        help="If launcher is going to be used, this option specifies the number"
        " of jobs to create.",
    )
    parser.add_argument(
        "--restrict-status",
        type=int,
        nargs="+",
        default=[4, 5],
        help="Only TIC IDs with status within the given list are included in "
        "the sampling (default: sample and changed_likelihood, i.e. prepared "
        "systems approved in the review). mcmc_sampling.py accepts only its "
        "--continue-status and --changed-likelihood-statuses.",
    )
    parser.add_argument(
        "-d", "--job-description", default="", help="Description of the job."
    )
    add_slurm_config(parser)
    parser.add_argument(
        "--continue-status",
        type=int,
        default=4,
        help="The single status value that mcmc_sampling.py should treat as "
        "'continue' (default: sample). Passed directly to mcmc_sampling.py.",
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
        "--update-git-hash",
        action="store_true",
        help="Pass --update-git-hash to mcmc_sampling.py: the samples files "
        "take the current commit instead of the one they were prepared "
        "with. Only if the likelihood did not change between the two.",
    )
    return parser.parse_args()


# Meant to function as callable
# pylint: disable=too-few-public-methods
class FileFromTemplate:
    """Create a file from a template given substitutions."""

    def __init__(self, fname, fixed_substitutions):
        """Read the specified template get ready to make files."""

        self._fname = fname
        self._fixed_substitutions = fixed_substitutions
        with open(
            fname.format(**fixed_substitutions, job_name="template"),
            "r",
            encoding="utf-8",
        ) as template_f:
            self._template_text = template_f.read()

    def __call__(self, var_substitution_list, write_suffix=""):
        """
        Create a file adding the given substitutions to the fixed ones.

        Args:
            var_substitution_list([dict]):    The substitutions of each entry
                (e.g. each target of a launcher commands file).

            write_suffix(str):    Write to the file's name with this appended
                (e.g. a temporary name, renamed once everything else
                succeeded); the name returned has no suffix.

        Returns:
            str:    The file's name.
        """

        def get_substitutions(var_substitutions):
            """Return the substitutions combining fixed and variable."""

            substitutions = self._fixed_substitutions.copy()
            substitutions.update(var_substitutions)
            if "job_group" in substitutions:
                substitutions["job_name"] = "{job_group}-{job_id}".format_map(
                    substitutions
                )
            else:
                substitutions["job_name"] = str(substitutions["job_id"])
            return substitutions

        fname = self._fname.format_map(
            get_substitutions(var_substitution_list[0])
        )
        dest_dir = os.path.dirname(fname)
        if not os.path.exists(dest_dir):
            os.makedirs(dest_dir)

        with open(fname + write_suffix, "w", encoding="utf-8") as outf:
            for var_substitutions in var_substitution_list:
                substitutions = get_substitutions(var_substitutions)
                file_contents = self._template_text
                for sub, value in substitutions.items():
                    file_contents = file_contents.replace(
                        f"@@{sub.upper()}@@", str(value)
                    )
                assert "@@" not in file_contents, (
                    "Not all substitutions filled in:\n" + file_contents
                )

                assert fname == self._fname.format_map(substitutions)
                outf.write(file_contents)
        return fname


# pylint: enable=too-few-public-methods


def get_status_args(config):
    """
    Return mcmc_sampling.py's status arguments for a job file.

    They state which statuses the job expects its targets to have; the
    launcher loop replaces them once a run moved its target to postprocess
    (TEC-157).
    """

    status_args = f"--continue-status {config.continue_status}"
    if config.changed_likelihood_statuses:
        status_args += " --changed-likelihood-statuses " + " ".join(
            str(s) for s in config.changed_likelihood_statuses
        )
    return status_args


def get_file_makers(job_group, config):
    """
    Return instances of :class:`FileFromTemplate`_ for creating job files.

    Args:
        job_group(JobGroup):    The job group, as in the jobs database.

        config:    The command line configuration.
    """

    extra_cmdline = ""
    if getattr(config, "ignore_git_hash", False):
        extra_cmdline = "--ignore-git-hash"
    elif getattr(config, "update_git_hash", False):
        extra_cmdline = "--update-git-hash"
    substitutions = {
        "hpc": config.hpc,
        "job_group": job_group.id,
        "review_table": job_group.select_tic_table,
        "postprocess_status": status_values["postprocess"],
        "status_args": get_status_args(config),
        "partition": config.partition,
        "mode": "launcher",
        "nodes_per_job": config.nodes_per_job,
        "ntics_per_job": config.nodes_per_job * tic_per_node[config.hpc],
        "num_parallel": config.num_parallel,
        "time_limit": config.time_limit,
        "processes_per_job": tic_per_node[config.hpc] * config.nodes_per_job,
        "extra_cmdline": extra_cmdline,
    }
    return {
        "slurm": FileFromTemplate(slurm_fname, substitutions),
        "launcher_cmd": FileFromTemplate(
            config.launcher_commands_fname, substitutions
        ),
    }


def get_priority_tics(fname):
    """Read high priority TICs from the given file."""

    with open(fname, "r", encoding="utf-8") as priority_file:
        return set((int(tic_str) for tic_str in priority_file.read().split()))


def get_pending_tics(
    config, SelectTICTable, db_session  # pylint: disable=invalid-name
):
    """Return ordered list of all TIC IDs for which sampling is pending."""

    ticid_select = (
        select(SelectTICTable.id)  # pylint: disable=no-member
        .filter_by(job_id=None)
        .where(
            SelectTICTable.status.in_(  # pylint: disable=no-member
                config.restrict_status
            )
        )
    )

    pending = db_session.scalars(ticid_select).all()
    if config.priority_tic_file:
        priority_tics = get_priority_tics(config.priority_tic_file)
        pending = set(pending)
        pending = list(pending & priority_tics) + list(pending - priority_tics)
    return pending


def copy_seeded_samples(tic_ids):
    """
    Start each target's chain from its prepared walkers.

    Copies the samples file written by the preparation (`paths.samples_seeded`)
    to where sampling reads and extends it (`paths.samples`), leaving the
    prepared one untouched. A target that already has a chain grown from its
    preparation continues it: the chain is never replaced. Every target is
    checked before anything is copied.

    Raises:
        FileNotFoundError:    If a target has no prepared samples file.

        FileExistsError:    If a target's chain is older than its prepared
            samples file (see `check_seeded_samples()`).
    """

    for tic_id in check_seeded_samples(tic_ids):
        destination = samples.format(tic_id=tic_id)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copy2(samples_seeded.format(tic_id=tic_id), destination)


def check_seeded_samples(tic_ids):
    """
    Check that each target's chain can be started or continued (see
    `copy_seeded_samples()`), without copying anything.

    Returns:
        list:    The targets without a chain, whose prepared walkers are to be
        copied.

    Raises:
        FileNotFoundError:    If a target has no prepared samples file.

        FileExistsError:    If a target's chain is older than its prepared
            samples file: it was prepared again after its chain started, so
            whether to keep the chain is a decision to make by hand.
    """

    to_copy = []
    for tic_id in tic_ids:
        source = samples_seeded.format(tic_id=tic_id)
        destination = samples.format(tic_id=tic_id)
        if not os.path.exists(source):
            raise FileNotFoundError(
                f"No prepared walkers for TIC {tic_id}: {source}"
            )
        if not os.path.exists(destination):
            to_copy.append(tic_id)
        elif os.path.getmtime(source) > os.path.getmtime(destination):
            raise FileExistsError(
                f"TIC {tic_id} was prepared again after its chain started: "
                f"{source} is newer than {destination}."
            )
    return to_copy


def create_job(  # pylint: disable=too-many-arguments, too-many-positional-arguments
    group_id,
    job_id,
    job_tic_ids,
    make_file,
    db_session,
    SelectTICTable,  # pylint: disable=invalid-name
):
    """Create a single job in the given group and return slurm filename."""

    copy_seeded_samples(job_tic_ids)
    db_session.execute(
        update(SelectTICTable),
        [
            {"id": tic_id, "job_group": group_id, "job_id": job_id}
            for tic_id in job_tic_ids
        ],
    )

    launcher_cmd = make_file["launcher_cmd"](
        [{"job_id": job_id, "ticid": tic_id} for tic_id in job_tic_ids]
    )
    return make_file["slurm"](
        [{"job_id": job_id, "launcher_cmd": launcher_cmd}]
    )


def create_job_group(config):
    """Create the new job group and return its slurm files."""

    SelectTICTable = get_ticid_select_tables(config.tic_table, must_exist=True)[
        0
    ]
    num_tics = config.nodes_per_job * tic_per_node[config.hpc]
    with Session.begin() as db_session:  # pylint: disable=no-member
        job_group = JobGroup(
            select_tic_table=config.tic_table,
            hpc=config.hpc,
            nodes_per_job=config.nodes_per_job,
            num_jobs=config.num_jobs,
            description=config.job_description,
        )
        db_session.add(job_group)
        db_session.flush()
        make_file = get_file_makers(job_group, config)
        pending_tics = get_pending_tics(config, SelectTICTable, db_session)
        assert len(pending_tics) >= num_tics * config.num_jobs, (
            f"Only {len(pending_tics)} TICs pending, "
            f"{num_tics * config.num_jobs} needed."
        )
        return [
            create_job(
                job_group.id,
                job_id,
                pending_tics[num_tics * job_id : num_tics * (job_id + 1)],
                make_file,
                db_session,
                SelectTICTable,
            )
            for job_id in range(config.num_jobs)
        ]


if __name__ == "__main__":
    create_job_group(parse_command_line())
