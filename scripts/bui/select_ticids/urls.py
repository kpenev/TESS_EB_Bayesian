"""Define the URL patterns for the sampling TICId selector."""

from django.urls import path

from .views import (
    TICIdSelectorView,
    toggle_data,
    replotlc,
    update_bad_sed_threshold,
    apply_likelihood_changes,
    apply_and_reprepare,
    update_postprocess_settings,
)
from .path_util import get_render_dir
from .data_model import status_names

# The decisions of the review pages: every status but 0 (shown as pending).
_states = [(value, name) for value, name in status_names.items() if value]


def get_review_urls(mode, table_name, states):
    """Return a list of URL patterns."""

    if mode in ["lightcurve", "starting", "best", "convergence"]:
        plot_dirs = (
            (
                get_render_dir(table_name, mode),
                "1 / 1 / 1 / 1",
            ),
        )
    elif mode == "sampling":
        plot_dirs = (
            (get_render_dir(table_name, "best"), "1 / 1 / span 1 / span 1"),
            (
                get_render_dir(table_name, "convergence"),
                "1 / 2 / span 1 / span 1",
            ),
            # The groups' corner plot, full width under the two, scaled to the
            # page's width: reached by scrolling down.
            (
                get_render_dir(table_name, "corner"),
                "2 / 1 / span 1 / span 2",
                "fit-width",
            ),
            # (
            #    get_render_dir(table_name, "starting"),
            #    "1 / 3 / span 1 / span 1"
            # ),
        )
    elif mode == "prepare":
        # The families (each family's best fit against the data, stacked best
        # first) on the left, the SED grid search corner plot on the right.
        # Above both, across the page, the record of a failed preparation, if
        # any (its row is empty otherwise).
        plot_dirs = (
            (
                get_render_dir(table_name, "prepare_failed"),
                "1 / 1 / span 1 / span 2",
            ),
            (
                get_render_dir(table_name, "prepare_families"),
                "2 / 1 / span 1 / span 1",
            ),
            (
                get_render_dir(table_name, "prepare_sed"),
                "2 / 2 / span 1 / span 1",
            ),
        )
    return [
        path(
            f"{table_name}/{mode}/{urltail}",
            TICIdSelectorView.as_view(
                reviewing=f"{table_name}_{mode}",
                tablename=table_name,
                plot_dirs=plot_dirs,
                rendered_only=True,
                states=states,
                grid={
                    "columns": "1fr 1fr",
                    # The sampling page's first row fills the visible area;
                    # the prepare page's first row is the failure record.
                    "rows": {
                        "sampling": "100% auto",
                        "prepare": "auto 1fr",
                    }.get(mode, "1fr"),
                },
                default_state="prepare" if mode == "prepare" else "pending",
            ),
            kwargs={"update_rendered": urltail.startswith("update_rendered/")},
            name=urlname,
        )
        for urltail, urlname in [
            ("", f"{table_name}_{mode}"),
            ("<slug:sort_state>/", f"{table_name}_{mode}_index"),
            (
                "<slug:sort_state>/<int:displayed_ticid>/",
                f"{table_name}_{mode}_jump",
            ),
            (
                "<slug:sort_state>/<int:displayed_ticid>/<slug:decision>/",
                f"{table_name}_{mode}_decision",
            ),
            (
                "update_rendered/<int:displayed_ticid>",
                f"{table_name}_{mode}_update_rendered",
            ),
        ]
    ]


urlpatterns = sum(
    (
        get_review_urls(
            plot_type,
            "sample_prsa",
            _states,
        )
        for plot_type in [
            "starting",
            "best",
            "convergence",
            "sampling",
            "prepare",
        ]
    ),
    get_review_urls(
        "lightcurve",
        "sample_prsa",
        _states,
    )
    + [
        path(
            "toggle_data/<int:ticid>/<slug:selection>/<slug:review_table>/"
            "<slug:mode>",
            toggle_data,
            name="toggle_data",
        ),
        path(
            "replotlc/<int:ticid>/<slug:review_table>",
            replotlc,
            name="replotlc",
        ),
        path(
            "update_sed_threshold/<int:ticid>/<slug:review_table>/"
            "<slug:mode>",
            update_bad_sed_threshold,
            name="update_sed_threshold",
        ),
        path(
            "apply_likelihood_changes/<int:ticid>/<slug:review_table>/"
            "<slug:mode>",
            apply_likelihood_changes,
            name="apply_likelihood_changes",
        ),
        path(
            "apply_and_reprepare/<int:ticid>/<slug:review_table>/"
            "<slug:mode>",
            apply_and_reprepare,
            name="apply_and_reprepare",
        ),
        path(
            "update_postprocess_settings/<int:ticid>/<slug:review_table>/"
            "<slug:mode>",
            update_postprocess_settings,
            name="update_postprocess_settings",
        ),
    ],
)
