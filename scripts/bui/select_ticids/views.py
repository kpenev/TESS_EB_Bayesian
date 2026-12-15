"""The available views for the app allowing the selection of TIC IDs."""

import sys
import json
from glob import glob
from os import path, remove
from base64 import b64encode
from functools import cached_property
from math import floor, log10, isfinite

sys.path.append(path.dirname(path.dirname(__file__)))

# pylint: disable=wrong-import-position
from astropy import units as units_module
from sqlalchemy import select, update, delete, func, and_, or_
from django.http import HttpResponseBadRequest
from django.shortcuts import render, redirect
from django.views import View
from django.template.defaultfilters import slugify

# False positive
# pylint: disable=import-error
from db_interface import Session

# pylint: enable=import-error
from download_lcs import get_available_sectors
from exclude_data import exclude_data
from cache_interface import CacheSession, CachedBLS, CachedSED
from sample_params import param_units, param_descriptions
from new_postprocess_job import (
    get_chain_steps,
    get_settings,
    is_due,
    parse_postprocess_args,
)
from paths import samples as samples_fname

from .data_model import (
    get_ticid_select_tables,
    PostprocessRegionDecision,
    PostprocessSettings,
    PrepareRequest,
    status_values,
)
from .path_util import get_render_dir
from . import plots

# Pages whose data controls stage changes until applied with a button
# (`apply_likelihood_changes()`), instead of applying them at once.
_SAMPLING_PLOT_MODES = frozenset(
    {"starting", "best", "convergence", "sampling", "prepare"}
)


def _read_records(plot_dirs, ticid):
    """
    Return the given TIC's text records in the plot directories.

    A record is ``tess<TIC>.txt`` (e.g. the record of a failed preparation),
    shown as text in its directory's grid area.

    Returns:
        [(str, str)]:    The text and grid area of each record.
    """

    records = []
    for dirname, area, *_ in plot_dirs:
        record_fname = path.join(dirname, f"tess{ticid}.txt")
        if path.exists(record_fname):
            with open(
                record_fname, encoding="utf-8", errors="replace"
            ) as record:
                records.append((record.read(), area))
    return records


def _plot_files(plot_dir, ticid):
    """
    Return the given TIC's plots in a render directory, in display order.

    That is ``tess<TIC>.png``, then the numbered ``tess<TIC>_<k>.png`` (e.g.
    one per family) by increasing ``k``.
    """

    numbered = {}
    for fname in glob(path.join(plot_dir, f"tess{ticid}_*.png")):
        suffix = path.basename(fname)[len(f"tess{ticid}_") : -len(".png")]
        if suffix.isdigit():
            numbered[int(suffix)] = fname
    single = path.join(plot_dir, f"tess{ticid}.png")
    return ([single] if path.exists(single) else []) + [
        numbered[k] for k in sorted(numbered)
    ]


def _format_values(values, spread, min_significant=2):
    """
    Format values to show their spread with ``min_significant`` digits.

    Values with no (or no finite) spread get ``min_significant + 2`` digits.
    """

    largest = max((abs(v) for v in values if isfinite(v) and v), default=0)
    if largest and isfinite(spread) and spread > 0:
        significant = max(
            min_significant,
            floor(log10(largest)) - floor(log10(spread)) + min_significant,
        )
    else:
        significant = min_significant + 2
    return [f"{v:#.{significant}g}" for v in values]


def _load_parameter_summary(plot_dir, ticid):
    """
    Return the TIC's parameter summary in a render directory, ready to show.

    That is ``tess<TIC>_parameters.json`` (see
    `chain_analysis.save_parameter_summary()`), with ``rows`` added: per
    parameter its name, unit, description and the formatted best value and
    quantiles. None if the directory has no summary for the TIC.
    """

    summary_fname = path.join(plot_dir, f"tess{ticid}_parameters.json")
    if not path.exists(summary_fname):
        return None
    with open(summary_fname, "r", encoding="utf-8") as summary_file:
        summary = json.load(summary_file)

    units = param_units | {
        "primary_mass": units_module.M_sun,
        "secondary_mass": units_module.M_sun,
    }
    descriptions = param_descriptions | {
        "primary_mass": "Primary mass",
        "secondary_mass": "Secondary mass",
    }
    summary["rows"] = []
    for name, values in summary["parameters"].items():
        unit = units[name].to_string()
        summary["rows"].append(
            (name, unit, descriptions[name])
            + tuple(
                _format_values(
                    [values["best"]] + values["quantiles"],
                    values["quantiles"][-1] - values["quantiles"][0],
                )
            )
        )
    return summary


def _get_postprocess_form(ticid, summary):
    """
    Return what the post-processing settings form shows for a target.

    Args:
        ticid(int):    The target.

        summary(dict or None):    Its convergence panel's summary (see
            `postprocess_figure.get_parameter_summary()`).

    Returns:
        dict or None:    The settings fields (current value, default), the
        note, the local chains (with whether each is declared converged for
        the post-processed chain), the post-processed chain length, and
        whether post-processing is due again (as new_postprocess_job.py
        decides); None without a post-processing summary.
    """

    if summary is None or "chain_steps" not in summary:
        return None
    defaults = parse_postprocess_args(["0"])
    with Session() as session:  # pylint: disable=not-callable
        row = session.get(PostprocessSettings, ticid)
        declared = set(
            session.scalars(
                select(PostprocessRegionDecision.region).where(
                    PostprocessRegionDecision.tic_id == ticid,
                    PostprocessRegionDecision.action == "declare_converged",
                    PostprocessRegionDecision.chain_steps
                    == summary["chain_steps"],
                )
            ).all()
        )
        chain_steps = get_chain_steps(samples_fname.format(tic_id=ticid))
        settings = get_settings(ticid, chain_steps, session, defaults)
    return {
        "fields": [
            {
                "name": name,
                "label": label,
                "value": (
                    ""
                    if getattr(row, name, None) is None
                    else (getattr(row, name))
                ),
                "default": getattr(defaults, option),
            }
            for name, label, option in (
                ("max_draws", "max draws per half", "extension_max_draws"),
                (
                    "max_local_steps",
                    "max local-chain steps",
                    "extension_max_local_steps",
                ),
                ("accepted_error", "accepted error", "convergence_max_error"),
                (
                    "main_margin",
                    "main-chain margin (1: off)",
                    "extension_main_margin",
                ),
                (
                    "local_margin",
                    "local-chain margin (1: off)",
                    "extension_local_margin",
                ),
            )
        ],
        "note": (row.note or "") if row is not None else "",
        "local_chains": [
            dict(chain, declared=chain["region"] in declared)
            for chain in summary["local_chains"]
        ],
        "chain_steps": summary["chain_steps"],
        "rerun_due": is_due(ticid, chain_steps, settings, defaults),
    }


class TICIdSelectorView(View):
    """Base for views that displays plots per TIC and allows selecting some."""

    reviewing = None
    tablename = None
    plot_dirs = ()
    rendered_only = False
    show_skipped = False
    states = [(1, "selected"), (2, "discarded")]
    grid = {"columns": "1fr", "rows": "1fr"}
    # The list (state slug) shown when the URL names none.
    default_state = "pending"

    @cached_property
    def _state_slug_to_ind(self):
        """Map decision/state slugs to their integer index."""

        return {slugify(label): ind for ind, label in self.states} | {
            "pending": 0
        }

    @cached_property
    def _state_ind_to_slug(self):
        """Inverse of ``_state_slug_to_ind``."""

        return {v: k for k, v in self._state_slug_to_ind.items()}

    def _apply_decision(
        self,
        db_session,
        SelectTICIDs,  # pylint: disable=invalid-name
        kwargs,
    ):
        """Apply DB updates for the user's decision on the displayed TIC.

        Reads ``decision`` and ``displayed_ticid`` from ``kwargs``.
        ``skip`` is a pure navigation action — no DB write. The caller
        decides whether to advance to the next TIC based on the
        decision slug.
        """

        decision = kwargs["decision"]
        if decision == "skip":
            return
        if decision == "enable-review":
            updates = {"skip_review": False}
        elif decision == "disable-review":
            updates = {"skip_review": True}
        else:
            new_status = self._state_slug_to_ind[decision]
            updates = {"status": new_status} if new_status else {}
        if updates:
            db_session.execute(
                update(SelectTICIDs)
                .filter_by(id=kwargs["displayed_ticid"])
                .values(**updates)
            )

    def _get_sector_context(self, ticid, pending_toggles=()):
        """Return the sector info to add to context for given TIC ID."""

        tic_excluded = set(exclude_data[ticid])
        for sel in pending_toggles:
            if sel in tic_excluded:
                tic_excluded.remove(sel)
            else:
                tic_excluded.add(sel)
        spoc_sectors = get_available_sectors(ticid, "SPOC")
        qlp_sectors = set(get_available_sectors(ticid, "QLP")) - set(
            spoc_sectors
        )
        enabled_prov = [
            prov for prov in ["SPOC", "QLP"] if prov not in tic_excluded
        ]
        if "OOE" not in tic_excluded:
            enabled_prov.append("OOE")

        return {
            "enabled_prov": enabled_prov,
            "spoc_sectors": [
                (
                    "SPOC" in enabled_prov and sector not in tic_excluded,
                    sector,
                )
                for sector in spoc_sectors
            ],
            "qlp_sectors": [
                (
                    "QLP" in enabled_prov and sector not in tic_excluded,
                    sector,
                )
                for sector in qlp_sectors
            ],
            "ooe_flags": [
                (
                    "OOE" in enabled_prov and "BLSOOE" not in tic_excluded,
                    "BLS",
                ),
            ],
        }

    def _outerjoin_rendered(
        self,
        select_stmt,
        SelectTICIDs,  # pylint: disable=invalid-name
        RenderedTable,  # pylint: disable=invalid-name
    ):
        """Outerjoin select with RenderedTable on the active plot type.

        The plot match restricts the join to the rendered plot type
        appropriate for the current review mode. No filters on
        ``rendered_only`` or ``skip_review`` are applied — use
        ``_filter_reviewable`` for navigation queries that need them.
        """

        mode = self.reviewing[  # pylint: disable=unsubscriptable-object
            len(self.tablename) + 1 :
        ]
        if mode == "sampling":
            # A target to post-process is reviewed on its convergence panel:
            # without one (not post-processed yet, or its stale results moved
            # away by the sync) it is not listed (TEC-162).
            to_postprocess = SelectTICIDs.status == status_values["postprocess"]
            match_plot = or_(
                and_(to_postprocess, RenderedTable.plot == "convergence"),
                and_(
                    ~to_postprocess,
                    RenderedTable.plot.in_(
                        ["best", "convergence", "corner", "starting"]
                    ),
                ),
            )
        elif mode == "prepare":
            # A failed preparation's record lists the target even if it
            # failed before making any image.
            match_plot = or_(
                *(
                    RenderedTable.plot == plot_type
                    for plot_type in [
                        "prepare_families",
                        "prepare_sed",
                        "prepare_failed",
                    ]
                )
            )
        else:
            match_plot = RenderedTable.plot == mode
        return select_stmt.outerjoin(
            RenderedTable,
            and_(
                SelectTICIDs.id == RenderedTable.id,
                match_plot,
            ),
        )

    def _filter_reviewable(
        self,
        select_stmt,
        SelectTICIDs,  # pylint: disable=invalid-name
        RenderedTable,  # pylint: disable=invalid-name
    ):
        """Outerjoin with RenderedTable and apply review filters.

        Skipped TICs are excluded unless ``self.show_skipped`` is true.
        Unrendered TICs are excluded when ``self.rendered_only`` is
        true.
        """

        select_stmt = self._outerjoin_rendered(
            select_stmt, SelectTICIDs, RenderedTable
        )
        if self.rendered_only:
            select_stmt = select_stmt.where(
                # pylint: disable=singleton-comparison
                RenderedTable.id
                != None
            )
        if not self.show_skipped:
            select_stmt = select_stmt.where(
                # pylint: disable=singleton-comparison
                SelectTICIDs.skip_review
                == False
            )
        return select_stmt

    def _get_context(  # pylint: disable=too-many-positional-arguments, too-many-arguments
        self,
        request,
        displayed_ticid,
        sort_state,
        SelectTICIDs,  # pylint: disable=invalid-name
        Rendered,  # pylint: disable=invalid-name
        db_session,
    ):
        """Return the context to render the view with."""

        mode = self.reviewing.rsplit("_", 1)[
            1
        ]  # pylint: disable=unsubscriptable-object

        select_expr = self._outerjoin_rendered(
            select(
                SelectTICIDs.id,
                Rendered.id != None,  # pylint: disable=singleton-comparison
                SelectTICIDs.skip_review,
            ),
            SelectTICIDs,
            Rendered,
        )

        context = {
            "review_table": self.tablename,
            "sort_state": sort_state,
            "by_state": [
                (
                    state_index,
                    db_session.execute(
                        select_expr.where(
                            SelectTICIDs.status == state
                        ).group_by(SelectTICIDs.id)
                    ).all(),
                )
                for state, state_index in ([(0, "pending")] + self.states)
            ],
            "decisions": tuple(s[1] for s in self.states) + ("skip",),
            "review": self.reviewing,
            "mode": mode,
            # The review tasks the navbar's drop-down switches between.
            "review_tasks": ("lightcurve", "prepare", "sampling"),
            "grid": self.grid,
            "images": [],
            "displayed_ticid": displayed_ticid,
        }
        # pylint: enable=no-member

        rendered_progress = dict(
            db_session.execute(
                select(
                    # False positive
                    # pylint: disable=not-callable
                    SelectTICIDs.rendered,
                    func.count(SelectTICIDs.id),
                    # pylint: enable=not-callable
                ).group_by(SelectTICIDs.rendered)
            ).all()
        )
        context["render_progress"] = (
            rendered_progress.get(1, 0),
            rendered_progress.get(0, 0) + rendered_progress.get(1, 0),
        )

        if displayed_ticid is None:
            return context

        displayed_skip_review = db_session.scalar(
            select(SelectTICIDs.skip_review).filter_by(id=displayed_ticid)
        )
        context["decisions"] = context["decisions"] + (
            "enable review" if displayed_skip_review else "disable review",
        )

        pending_changes = {}
        if mode in _SAMPLING_PLOT_MODES:
            pending_changes = request.session.get("pending_changes", {}).get(
                str(displayed_ticid), {}
            )
        pending_toggles = pending_changes.get("toggles", [])

        with CacheSession.begin() as cache:  # pylint: disable=no-member
            context["needs_replot"] = (
                cache.scalar(
                    select(
                        func.count(  # pylint: disable=not-callable
                            CachedBLS.tic_id
                        )
                    ).filter_by(tic_id=displayed_ticid)
                )
                == 0
            )
            cached_sed = cache.execute(
                select(CachedSED).filter_by(tic_id=displayed_ticid)
            ).scalar_one_or_none()
            db_threshold = (
                cached_sed.bad_sed_threshold
                if cached_sed and cached_sed.bad_sed_threshold is not None
                else CachedSED.default_bad_sed_threshold
            )
            db_penalty = (
                cached_sed.bad_sed_penalty
                if cached_sed and cached_sed.bad_sed_penalty is not None
                else CachedSED.default_bad_sed_penalty
            )
        context["bad_sed_threshold"] = (
            pending_changes["bad_sed_threshold"]
            if "bad_sed_threshold" in pending_changes
            else db_threshold
        )
        context["bad_sed_penalty"] = (
            pending_changes["bad_sed_penalty"]
            if "bad_sed_penalty" in pending_changes
            else db_penalty
        )
        context["has_pending_changes"] = bool(
            pending_toggles
            or "bad_sed_threshold" in pending_changes
            or "bad_sed_penalty" in pending_changes
        )
        context.update(
            self._get_sector_context(displayed_ticid, pending_toggles)
        )
        # One entry per plot directory, with all of the TIC's images there
        # (shown one below the other in the directory's grid area), followed
        # by the TIC's parameter summary there, if any.
        # An optional third element of a plot directory is a CSS class for
        # its images (e.g. fit-width: scaled to the width of their area).
        for dirname, area, *image_class in self.plot_dirs:
            encoded = []
            for plot_fname in _plot_files(dirname, displayed_ticid):
                with open(plot_fname, "rb") as plotf:
                    encoded.append(b64encode(plotf.read()).decode("utf-8"))
            if encoded:
                context["images"].append(
                    (
                        dirname,
                        encoded,
                        area,
                        _load_parameter_summary(dirname, displayed_ticid),
                        image_class[0] if image_class else "",
                    )
                )
        context["records"] = _read_records(self.plot_dirs, displayed_ticid)
        # The post-processing settings form, next to the error table of the
        # panel with a post-processing summary.
        context["postprocess_form"] = next(
            (
                _get_postprocess_form(displayed_ticid, entry[3])
                for entry in context["images"]
                if entry[3] is not None and "chain_steps" in entry[3]
            ),
            None,
        )

        return context

    def get(self, request, **kwargs):
        """Allow user to review LCs from Villanova catalog and select some."""

        print(f"Select TIC ID view with kwargs: {kwargs}")
        if "sort_state" not in kwargs:
            kwargs["sort_state"] = self.default_state

        print(f"State slugs: {self._state_ind_to_slug!r}")
        # That's the whole point
        # pylint: disable=no-member
        # This is actually a class
        # pylint: disable=invalid-name
        SelectTICIDs, Rendered = get_ticid_select_tables(
            self.tablename,
            tuple(e[0] for e in self.plot_dirs),
            refresh_rendered=kwargs.get("update_rendered", False),
        )
        # pylint: enable=no-member
        # pylint: enable=invalid-name

        # False positive
        # pylint: disable=no-member
        with Session.begin() as db_session:
            # A decision stays in the list being reviewed (its URL's state);
            # reading the TIC's status instead would switch lists when the
            # same decision arrives twice (a double click), since the first
            # request already changed that status. Only a jump to a TIC shows
            # the list of its own status.
            if "displayed_ticid" not in kwargs or "decision" in kwargs:
                sort_state_index = self._state_slug_to_ind[kwargs["sort_state"]]
            else:
                sort_state_index = db_session.scalar(
                    select(SelectTICIDs.status).filter_by(
                        id=kwargs["displayed_ticid"]
                    )
                )
                kwargs["sort_state"] = self._state_ind_to_slug[sort_state_index]

            if "decision" in kwargs:
                assert "displayed_ticid" in kwargs
                self._apply_decision(db_session, SelectTICIDs, kwargs)
            if "displayed_ticid" not in kwargs or (
                "decision" in kwargs and kwargs["decision"] != "enable-review"
            ):
                select_ticid = self._filter_reviewable(
                    select(SelectTICIDs.id), SelectTICIDs, Rendered
                ).where(SelectTICIDs.status == sort_state_index)
                if "displayed_ticid" in kwargs:
                    select_ticid = select_ticid.where(
                        SelectTICIDs.id > kwargs["displayed_ticid"]
                    )

                next_ticid = db_session.scalar(
                    select_ticid.order_by(SelectTICIDs.id)
                )
                if next_ticid is None and "decision" in kwargs:
                    kwargs["displayed_ticid"] = None
                else:
                    kwargs["displayed_ticid"] = (
                        next_ticid
                        or db_session.scalar(
                            select(SelectTICIDs.id).where(
                                SelectTICIDs.status == sort_state_index
                            )
                        )
                        or db_session.scalar(
                            self._filter_reviewable(
                                select(SelectTICIDs.id),
                                SelectTICIDs,
                                Rendered,
                            )
                            .where(SelectTICIDs.status == sort_state_index)
                            .order_by(SelectTICIDs.id)
                        )
                    )

                print(f"Selected TIC ID: {kwargs['displayed_ticid']}")

            context = self._get_context(
                request,
                kwargs["displayed_ticid"],
                kwargs["sort_state"],
                SelectTICIDs,
                Rendered,
                db_session,
            )
        return render(request, "select_ticids/index.html", context)


def toggle_data(request, ticid, selection, review_table, mode):
    """Switch the state (enabled/disabled) for given data for given TIC ID."""

    if selection == "BLS":
        selection = "BLSOOE"
    elif selection not in ["OOE", "SPOC", "QLP"]:
        selection = int(selection)

    if mode in _SAMPLING_PLOT_MODES:
        pending_changes = request.session.get("pending_changes", {})
        tic_pending = pending_changes.setdefault(str(ticid), {})
        pending_toggles = tic_pending.setdefault("toggles", [])
        if selection in pending_toggles:
            pending_toggles.remove(selection)
        else:
            pending_toggles.append(selection)
        request.session["pending_changes"] = pending_changes
        request.session.modified = True
        return redirect(
            f"{review_table}_{mode}_jump",
            sort_state="pending",
            displayed_ticid=ticid,
        )

    excluded = exclude_data[ticid]
    if selection in excluded:
        excluded.remove(selection)
    else:
        excluded.add(selection)

    if mode == "lightcurve":
        with CacheSession.begin() as cache:  # pylint: disable=no-member
            cache.execute(delete(CachedBLS).filter_by(tic_id=ticid))

    return redirect(
        f"{review_table}_lightcurve_jump",
        sort_state="pending",
        displayed_ticid=ticid,
    )


def replotlc(_, ticid, review_table):
    """Re-generate the lightcurve plot for the given TIC ID."""

    plot_fname = path.join(
        get_render_dir(review_table, "lightcurve"), f"tess{ticid}.png"
    )
    if path.exists(plot_fname):
        remove(plot_fname)

    plots.lightcurve(ticid, plot_fname)
    return redirect(
        f"{review_table}_lightcurve_jump",
        sort_state="pending",
        displayed_ticid=ticid,
    )


def _get_bad_sed(ticid):
    """Return the current bad SED threshold and penalty of the given TIC ID."""

    with CacheSession.begin() as cache:  # pylint: disable=no-member
        cached_sed = cache.get(CachedSED, ticid)
        return {
            key: (
                getattr(cached_sed, key)
                if cached_sed is not None
                and getattr(cached_sed, key) is not None
                else getattr(CachedSED, f"default_{key}")
            )
            for key in ("bad_sed_threshold", "bad_sed_penalty")
        }


def _record_bad_sed(ticid, values):
    """Set new bad SED threshold/penalty for the given TIC id."""

    with CacheSession.begin() as cache:  # pylint: disable=no-member
        cached_sed = cache.get(CachedSED, ticid)
        if cached_sed is None:
            cache.add(CachedSED(tic_id=ticid, **values))
        else:
            for key, value in values.items():
                setattr(cached_sed, key, value)


def update_bad_sed_threshold(request, ticid, review_table, mode):
    """Stage or apply bad SED parameters for the given TIC ID."""

    threshold_str = request.POST.get("bad_sed_threshold", "").strip()
    penalty_str = request.POST.get("bad_sed_penalty", "").strip()
    if mode in _SAMPLING_PLOT_MODES:
        pending_changes = request.session.get("pending_changes", {})
        tic_pending = pending_changes.setdefault(str(ticid), {})
        if threshold_str:
            tic_pending["bad_sed_threshold"] = float(threshold_str)
        if penalty_str:
            tic_pending["bad_sed_penalty"] = float(penalty_str)
        if threshold_str or penalty_str:
            request.session["pending_changes"] = pending_changes
            request.session.modified = True
        return redirect(
            f"{review_table}_{mode}_jump",
            sort_state="pending",
            displayed_ticid=ticid,
        )
    values = {}
    if threshold_str:
        values["bad_sed_threshold"] = float(threshold_str)
    if penalty_str:
        values["bad_sed_penalty"] = float(penalty_str)
    if values:
        _record_bad_sed(ticid, values)
    return redirect(
        f"{review_table}_{mode}_jump",
        sort_state="pending",
        displayed_ticid=ticid,
    )


def _apply_pending_changes(request, ticid):
    """
    Apply the staged data selection and SED changes of the given TIC ID.

    The SED form submits both fields, filled with the current values, so a
    staged SED value counts as a change only if it differs from the current
    one.

    Returns:
        (str, bool, bool):    A description of what changed, whether the
            data selection changed, and whether the bad SED threshold or
            penalty changed.
    """

    pending_changes = request.session.get("pending_changes", {})
    tic_pending = pending_changes.pop(str(ticid), {})
    request.session["pending_changes"] = pending_changes
    request.session.modified = True

    changes = []
    for selection in tic_pending.get("toggles", []):
        excluded = exclude_data[ticid]
        if selection in excluded:
            excluded.remove(selection)
            changes.append(f"include {selection}")
        else:
            excluded.add(selection)
            changes.append(f"exclude {selection}")
    data_changed = bool(changes)

    current_sed = _get_bad_sed(ticid)
    sed_values = {
        key: float(tic_pending[key])
        for key in current_sed
        if key in tic_pending and float(tic_pending[key]) != current_sed[key]
    }
    if sed_values:
        _record_bad_sed(ticid, sed_values)
        changes.extend(f"{key}={value:g}" for key, value in sed_values.items())

    return ", ".join(changes), data_changed, bool(sed_values)


def apply_likelihood_changes(request, ticid, review_table, mode):
    """
    Apply the staged changes; sample the TIC with the new likelihood.

    The status becomes changed_likelihood: the TIC is sampled from its
    current walkers (`mcmc_sampling.py --changed-likelihood`).
    """

    _apply_pending_changes(request, ticid)
    # The URL needs a sort_state, but with a TIC given the view continues in
    # the list of that TIC's status (see `TICIdSelectorView.get()`).
    return redirect(
        f"{review_table}_{mode}_decision",
        sort_state="pending",
        decision="changed_likelihood",
        displayed_ticid=ticid,
    )


def update_postprocess_settings(request, ticid, review_table, mode):
    """
    Save a target's post-processing settings and local-chain declarations.

    The settings go to its postprocess_prsa row (an empty field resets one to
    its default). The local chains checked as declared converged replace the
    target's declare_converged decisions for the post-processed chain length
    (the form's ``chain_steps``); only chains past their burn-in can be
    checked (postprocess.py refuses the others too). The target keeps its
    status: settings that differ from those its post-processing ran with make
    it due again (see new_postprocess_job.py), and the next sync sends them to
    the sampling host.
    """

    def get_number(name, convert):
        """Return a submitted number, or None if the field is empty."""

        text = request.POST.get(name, "").strip()
        return convert(text) if text else None

    chain_steps = int(request.POST["chain_steps"])
    declared = sorted(
        int(name[len("declare_") :])
        for name in request.POST
        if name.startswith("declare_")
    )
    # The same limits postprocess.py enforces, so the run cannot refuse them.
    defaults = parse_postprocess_args(["0"])
    margins = {
        name: get_number(name, float)
        for name in ("main_margin", "local_margin")
    }
    effective = {
        name: (
            getattr(defaults, f"extension_{name}") if value is None else value
        )
        for name, value in margins.items()
    }
    if not all(0 < value <= 1 for value in effective.values()) or (
        effective["local_margin"] < effective["main_margin"]
    ):
        return HttpResponseBadRequest(
            f"Margins {effective} refused: each must be in (0, 1] and the "
            "local-chain margin at least the main-chain one (an empty field "
            "means the default)."
        )
    with Session.begin() as session:  # pylint: disable=no-member
        row = session.get(PostprocessSettings, ticid)
        if row is None:
            row = PostprocessSettings(id=ticid)
            session.add(row)
        row.max_draws = get_number("max_draws", int)
        row.max_local_steps = get_number("max_local_steps", int)
        row.accepted_error = get_number("accepted_error", float)
        row.main_margin = margins["main_margin"]
        row.local_margin = margins["local_margin"]
        row.note = request.POST.get("note", "").strip() or None
        session.flush()
        session.execute(
            delete(PostprocessRegionDecision).where(
                PostprocessRegionDecision.tic_id == ticid,
                PostprocessRegionDecision.action == "declare_converged",
                PostprocessRegionDecision.chain_steps == chain_steps,
            )
        )
        for region in declared:
            session.add(
                PostprocessRegionDecision(
                    tic_id=ticid,
                    action="declare_converged",
                    region=region,
                    chain_steps=chain_steps,
                )
            )
    return redirect(
        f"{review_table}_{mode}_jump",
        sort_state=request.POST.get("sort_state", "pending"),
        displayed_ticid=ticid,
    )


def apply_and_reprepare(request, ticid, review_table, mode):
    """
    Apply the staged changes and request the TIC's preparation again.

    The status becomes prepare and the TIC's review images are removed, so
    it leaves the review list until it is prepared again. A
    `PrepareRequest` records from which step to redo the preparation: the
    SED search if the bad SED threshold or penalty changed, else the light
    curve fits. If the data selection changed, the cached BLS is dropped,
    so that the new preparation uses a BLS of the data it fits (the prior
    ranges of the period and eclipse time come from it).
    """

    changes, data_changed, sed_changed = _apply_pending_changes(request, ticid)
    # The review images and the record of an earlier failed preparation.
    plot_types = ("prepare_families", "prepare_sed", "prepare_failed")
    for plot_type in plot_types:
        for plot_fname in _plot_files(
            get_render_dir(review_table, plot_type), ticid
        ):
            remove(plot_fname)
    failure_record = path.join(
        get_render_dir(review_table, "prepare_failed"), f"tess{ticid}.txt"
    )
    if path.exists(failure_record):
        remove(failure_record)

    if data_changed:
        with CacheSession.begin() as cache:  # pylint: disable=no-member
            cache.execute(delete(CachedBLS).filter_by(tic_id=ticid))

    # pylint: disable=invalid-name
    _, RenderedTable = get_ticid_select_tables(review_table, must_exist=True)
    # pylint: enable=invalid-name
    with Session.begin() as db_session:  # pylint: disable=no-member
        db_session.execute(
            delete(RenderedTable).where(
                RenderedTable.id == ticid,
                RenderedTable.plot.in_(plot_types),
            )
        )
        db_session.add(
            PrepareRequest(
                tic_id=ticid,
                select_tic_table=review_table,
                restart_step=(
                    "sed_grid_search" if sed_changed else "sed_seeded_fits"
                ),
                changes=changes or "none",
            )
        )

    # See `apply_likelihood_changes()` for sort_state.
    return redirect(
        f"{review_table}_{mode}_decision",
        sort_state="pending",
        decision="prepare",
        displayed_ticid=ticid,
    )
