"""
The review statuses as sampling uses them (TEC-157).

A sampling run checks at its start that its target is to be sampled (and
whether its likelihood changed), and moves it to post-processing once it has
saved steps.
"""

import logging

from sqlalchemy import select, update

from bui.db_interface import Session
from bui.select_ticids.data_model import (
    JobGroup,
    get_ticid_select_tables,
    status_values,
)

_logger = logging.getLogger(__name__)


class NotToSampleError(ValueError):
    """The target should not be sampled now (see `detect_likelihood_change`)."""


def detect_likelihood_change(tic_id, config):
    """Return True if the likelihood changed for tic_id, False to continue.

    Looks up tic_id in the BUI job-group tables and compares its status
    to --continue-status and --changed-likelihood-statuses.  Raises
    NotToSampleError if the TIC is not in any job group or its status matches
    neither: this guards against sampling a target that should not be (e.g.
    its job file was not updated after its status changed). The launcher
    loop stops retrying such a target (exit code 4, see mcmc_sampling.py's
    ``__main__`` block).
    """

    status = None
    matched_job_group = None
    with Session.begin() as db_session:  # pylint: disable=no-member
        job_groups = db_session.execute(select(JobGroup)).scalars().all()
        for job_group in job_groups:
            # This is actually a class
            # pylint: disable=invalid-name
            SelectTable = get_ticid_select_tables(
                job_group.select_tic_table, must_exist=True
            )[0]
            # pylint: enable=invalid-name
            tic_entry = db_session.execute(
                select(SelectTable).filter_by(id=tic_id, job_group=job_group.id)
            ).scalar_one_or_none()
            if tic_entry is None:
                continue
            assert status is None, f"TIC {tic_id} found in multiple job groups!"
            status = tic_entry.status
            matched_job_group = job_group

        if status is None:
            raise NotToSampleError(
                f"TIC {tic_id} not found in any job group table."
            )
        if status == config.continue_status:
            return False, matched_job_group.select_tic_table
        if status in config.changed_likelihood_statuses:
            return True, matched_job_group.select_tic_table
        raise NotToSampleError(
            f"TIC {tic_id} has status {status} in table "
            f"{matched_job_group.select_tic_table!r} "
            f"(job group {matched_job_group.id})"
            f", which is neither the continue status "
            f"({config.continue_status}) nor one of the "
            f"changed-likelihood statuses "
            f"({config.changed_likelihood_statuses})."
        )


def mark_for_postprocessing_after_flush(
    backend, config, new_status="postprocess"
):
    """
    Set the target's status to postprocess once this run has saved steps.

    After the first buffer of steps this run writes to the samples file, the
    target's status in its review table becomes ``new_status`` (from sample
    or changed_likelihood), once (TEC-157 comment of 2026-12-05): the target
    goes to post-processing and review after this job's run, and the
    launcher loop resumes it with that status if it has to retry. A run that
    fails before saving any steps leaves the status unchanged.

    Args:
        backend(HDFBackend):    The samples file this run writes to.

        config:    The command line configuration (``tic_id`` and
            ``ticid_select_table``).

        new_status(str):    The name of the status to set.
    """

    def mark():
        """Set the status, once."""

        backend.after_flush = None
        with Session.begin() as db_session:  # pylint: disable=no-member
            db_session.execute(
                update(
                    get_ticid_select_tables(
                        config.ticid_select_table, must_exist=True
                    )[0]
                )
                .filter_by(id=config.tic_id)
                .values(status=status_values[new_status])
            )
        _logger.info(
            "TIC %d: steps saved, status set to %s.",
            config.tic_id,
            new_status,
        )

    backend.after_flush = mark
