"""On-the-fly creation of tables to track TIC selection."""

import re
from glob import glob
from os import path
from datetime import datetime

from sqlalchemy import (
    TIMESTAMP,
    inspect,
    ForeignKey,
    func,
    delete,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from bui.db_interface import db_engine, Session
from .path_util import parse_render_dir

# The status values of the TIC tables and their names, the only definition
# (the BUI's pages and the scripts all use this).
status_names = {
    0: "unreviewed",
    1: "bad",
    2: "prepare",
    3: "fix",
    4: "sample",
    5: "changed_likelihood",
    # Sampling stopped: waiting for post-processing and its review.
    6: "postprocess",
    7: "prepare_failed",
    # Accepted at the post-processing review: ready for a release file.
    8: "release",
    # Set by the release script once the release file exists.
    9: "finished",
}
# The same, by name: the value of each status.
status_values = {name: value for value, name in status_names.items()}


class SelectTICIDBase(  # pylint: disable=too-few-public-methods
    DeclarativeBase
):
    """Base class for tables that track TIC ID selection."""

    id: Mapped[int] = mapped_column(
        primary_key=True,
        doc="Unique identifier for the job collection",
    )
    timestamp: Mapped[datetime] = mapped_column(
        TIMESTAMP,
        nullable=False,
        default=func.now(),  # pylint: disable=not-callable
        onupdate=func.now(),  # pylint: disable=not-callable
        doc="When record was last changed",
    )


class JobGroup(SelectTICIDBase):  # pylint: disable=too-few-public-methods
    """The group of jobs used to sample a collection of TICs."""

    __tablename__ = "job_groups"

    select_tic_table: Mapped[str] = mapped_column(
        nullable=False,
        doc="The table of TICs this job group is sampling from.",
    )
    hpc: Mapped[str] = mapped_column(
        nullable=False,
        doc="The HPC system this job collection is/was running on.",
    )
    nodes_per_job: Mapped[int] = mapped_column(
        doc="The number of nodes each job of this collection uses."
    )
    num_jobs: Mapped[int] = mapped_column(
        nullable=False, doc="The number of jobs in the job collection."
    )
    description: Mapped[str | None] = mapped_column(
        doc="User supplied description of the job group."
    )


if not inspect(db_engine).has_table(JobGroup.__tablename__):
    JobGroup.__table__.create(db_engine)


class PrepareRequest(SelectTICIDBase):  # pylint: disable=too-few-public-methods
    """
    A request to redo the sampling preparation of a TIC after a review.

    Recorded by the BUI's "apply and re-prepare"; the machine running the
    preparation reads the requests, redoes the preparation from
    ``restart_step`` and clears them (see sampling_pipeline.md).
    """

    __tablename__ = "prepare_requests"

    tic_id: Mapped[int] = mapped_column(
        nullable=False, doc="The TIC to prepare again."
    )
    select_tic_table: Mapped[str] = mapped_column(
        nullable=False, doc="The table of TICs the reviewed TIC belongs to."
    )
    restart_step: Mapped[str] = mapped_column(
        nullable=False,
        doc=(
            "The first step of prepare_sampling.sh to redo: sed_grid_search "
            "(SED threshold changed) or sed_seeded_fits (data excluded)."
        ),
    )
    changes: Mapped[str] = mapped_column(
        nullable=False, doc="What the review changed (human readable)."
    )


if not inspect(db_engine).has_table(PrepareRequest.__tablename__):
    PrepareRequest.__table__.create(db_engine)


class PostprocessSettings(
    SelectTICIDBase
):  # pylint: disable=too-few-public-methods
    """
    A target's post-processing settings from the review, and its last verdict.

    One row per post-processed target (``id`` is the TIC, as in
    ``sample_prsa``). A null setting means the post-processing default. The
    settings stay in force for every later run (TEC-150 comment of
    2026-12-03); the decisions about single regions are in
    `PostprocessRegionDecision`.
    """

    __tablename__ = "postprocess_prsa"

    max_draws: Mapped[int | None] = mapped_column(
        doc="Bridge draws per half allowed (default: postprocess.py's "
        "--extension-max-draws)."
    )
    max_local_steps: Mapped[int | None] = mapped_column(
        doc="Local-chain steps allowed (default: postprocess.py's "
        "--extension-max-local-steps)."
    )
    accepted_error: Mapped[float | None] = mapped_column(
        doc="The limit on each quantile's error accepted at review instead of "
        "the default (postprocess.py's --convergence-max-error)."
    )
    main_margin: Mapped[float | None] = mapped_column(
        doc="The main-chain margin, in (0, 1], 1 to switch it off (default: "
        "postprocess.py's --extension-main-margin)."
    )
    local_margin: Mapped[float | None] = mapped_column(
        doc="The local-chain margin, in (0, 1], at least the main-chain one "
        "(default: postprocess.py's --extension-local-margin)."
    )
    note: Mapped[str | None] = mapped_column(
        doc="The reviewer's reason for the settings (human readable)."
    )
    chain_steps: Mapped[int | None] = mapped_column(
        doc="The length of the chain the last run post-processed (the verdict "
        "below is that run's; filled here from its post-processing file). "
        "Region decisions with another chain_steps are out of date."
    )
    stop_reason: Mapped[str | None] = mapped_column(
        doc="The last run's verdict: converged, or what the review is for."
    )
    converged: Mapped[bool | None] = mapped_column(
        doc="Whether the last run converged."
    )
    git_hash: Mapped[str | None] = mapped_column(
        doc="The code the last run used."
    )


class PostprocessRegionDecision(
    SelectTICIDBase
):  # pylint: disable=too-few-public-methods
    """
    A review decision about one region of a post-processed target.

    Regions are numbered by each post-processing run, so a decision names the
    run by the chain length it post-processed. After the main chain is
    extended, all of a target's decisions are deleted and its confined chains
    restarted (TEC-150 comment of 2026-12-04).
    """

    __tablename__ = "postprocess_prsa_regions"

    tic_id: Mapped[int] = mapped_column(
        ForeignKey(
            f"{PostprocessSettings.__tablename__}.id",
            onupdate="CASCADE",
            ondelete="CASCADE",
        ),
        nullable=False,
        doc="The target.",
    )
    action: Mapped[str] = mapped_column(
        nullable=False,
        doc="declare_converged (a small region's local chain) or sample_alone "
        "(a large group sampled confined to its region, TEC-152).",
    )
    region: Mapped[int] = mapped_column(
        nullable=False,
        doc="The region's number in the post-processing of chain_steps.",
    )
    chain_steps: Mapped[int] = mapped_column(
        nullable=False,
        doc="The length of the chain whose post-processing numbered the "
        "regions.",
    )


for _table in (PostprocessSettings, PostprocessRegionDecision):
    if not inspect(db_engine).has_table(_table.__tablename__):
        _table.__table__.create(db_engine)

# Settings added after the table was created (TEC-147 comment of 2026-12-06
# on the margins). Like a new table, a new column made while another process
# imports this module may make that process exit once (TEC-147 comment of
# 2026-12-04).
_existing_columns = {
    column["name"]
    for column in inspect(db_engine).get_columns(
        PostprocessSettings.__tablename__
    )
}
for _column in ("main_margin", "local_margin"):
    if _column not in _existing_columns:
        with db_engine.begin() as _connection:
            _connection.execute(
                text(
                    f"ALTER TABLE {PostprocessSettings.__tablename__} "
                    f"ADD COLUMN {_column} FLOAT"
                )
            )


def get_ticids(plot_dir):
    """
    Return the TIC IDs with corresponding plots in the given directory.

    A TIC's plot is ``tess<TIC>.<ext>``, or several numbered ones
    ``tess<TIC>_<k>.<ext>`` (e.g. one per family); each TIC is returned once.
    Text files count too (``prepare_failed/tess<TIC>.txt``: the record of a
    failed preparation).
    """

    plot_name_rex = re.compile(
        r"tess(?P<tic>[0-9]+)(_[0-9]+)?\.(?P<ext>[a-zA-Z]+)$"
    )
    tics = set()
    for plot_fname in glob(path.join(plot_dir, "*")):
        parsed = plot_name_rex.match(path.basename(plot_fname))
        if parsed and parsed["ext"] in ("png", "jpg", "jpeg", "pdf", "txt"):
            tics.add(int(parsed["tic"]))
    return tics


def set_rendered(RenderedTable, plot_dirs):  # pylint: disable=invalid-name
    """
    Update the rendered plots of the given directories' plot types.

    Only the rows of those plot types are replaced; other pages' plot types
    are left as they are.
    """

    with Session.begin() as db_session:  # pylint: disable=no-member
        db_session.execute(
            delete(RenderedTable).where(
                RenderedTable.plot.in_(
                    [parse_render_dir(plot_dir)[1] for plot_dir in plot_dirs]
                )
            )
        )

        for plot_dir in plot_dirs:
            rendered_tics = list(get_ticids(plot_dir))
            print(
                f"Setting {len(rendered_tics)} rendered plots in directory: "
                f"{plot_dir!r}"
            )
            if rendered_tics:
                db_session.execute(
                    insert(RenderedTable),
                    [
                        {"id": tic_id, "plot": parse_render_dir(plot_dir)[1]}
                        for tic_id in rendered_tics
                    ],
                )


def get_ticid_select_tables(
    tablename, plot_dirs=(), must_exist=False, refresh_rendered=False
):
    """Create a table for tracking TIC ID selection with given name."""

    # pylint: disable=too-few-public-methods
    class SelectTable(SelectTICIDBase):
        """The table for tracking TIC ID selection."""

        __tablename__ = tablename
        __table_args__ = {"extend_existing": True}

        status: Mapped[int] = mapped_column(
            doc="Status assigned to the TIC ID (selection dependent).",
        )
        rendered: Mapped[int] = mapped_column(doc="1 - rendered, 0 - not")

        skip_review: Mapped[bool] = mapped_column(
            default=False,
            server_default="0",
            nullable=False,
            doc=(
                "If true, hide this TIC from review listings. "
                "Independent of status / sampling inclusion."
            ),
        )

        job_group: Mapped[int] = mapped_column(
            ForeignKey(
                "job_groups.id", onupdate="CASCADE", ondelete="RESTRICT"
            ),
        )

        job_id: Mapped[int] = mapped_column(
            doc="The ID of the job this TIC is assigned to.",
        )

        def __str__(self):
            # pylint: disable=no-member
            return (
                f"{self.id}: status={self.status}, job grp={self.job_group}, "
                f"job={self.job_id} ({self.timestamp})"
            )
            # pylint: enable=no-member

    class RenderedTable(SelectTICIDBase):
        """The table tracking which plots are available."""

        __tablename__ = tablename + "_rendered"
        __table_args__ = {"extend_existing": True}

        plot: Mapped[str] = mapped_column(
            primary_key=True,
            doc="The type of plot available for this TIC",
        )

    # pylint: enable=too-few-public-methods

    if not inspect(db_engine).has_table(tablename):
        assert (
            not must_exist
        ), f"Table {tablename} must already exist, not creating!"
        assert plot_dirs is not None
        SelectTable.__table__.create(db_engine)
    else:
        existing_cols = {
            c["name"] for c in inspect(db_engine).get_columns(tablename)
        }
        if "skip_review" not in existing_cols:
            with db_engine.begin() as conn:
                conn.execute(
                    text(
                        f"ALTER TABLE {tablename} ADD COLUMN "
                        "skip_review BOOLEAN NOT NULL DEFAULT 0"
                    )
                )

    if not inspect(db_engine).has_table(RenderedTable.__tablename__):
        RenderedTable.__table__.create(db_engine)
        refresh_rendered = True
    if refresh_rendered:
        set_rendered(RenderedTable, plot_dirs)

    return SelectTable, RenderedTable


def clear_skip_review(tic_id):
    """Clear skip_review on tic_id across every review table.

    Discovers review tables via ``JobGroup.select_tic_table`` and runs
    an idempotent ``UPDATE ... WHERE skip_review = True`` against each,
    so already-cleared rows don't get their timestamp bumped.
    """

    with Session.begin() as db_session:  # pylint: disable=no-member
        review_tables = set(
            db_session.scalars(select(JobGroup.select_tic_table)).all()
        )
    for tablename in review_tables:
        # pylint: disable=invalid-name
        SelectTable, _ = get_ticid_select_tables(tablename, must_exist=True)
        # pylint: enable=invalid-name
        with Session.begin() as db_session:  # pylint: disable=no-member
            db_session.execute(
                update(SelectTable)
                .where(
                    SelectTable.id == tic_id,
                    # pylint: disable=singleton-comparison
                    SelectTable.skip_review == True,
                )
                .values(skip_review=False)
            )
