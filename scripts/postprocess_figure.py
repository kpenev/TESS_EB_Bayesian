"""
Draw the review figure and parameter summary of a post-processed target.

The figure (TEC-150, agreed on a mock-up 2026-12-04) has one panel per large
group, each quantile's Raftery-Lewis burn-in against the group's discard and
the steps after it, and one panel of each quantile's error of the combined
posterior, split by group and, within a group's piece, by source (main chain,
local chain, bridge draws). Both are drawn from the post-processing file alone
(see `postprocess_results.read_results()`).
"""

from textwrap import fill

from matplotlib import colormaps, pyplot
from matplotlib.patches import Rectangle
from matplotlib.patheffects import Normal, Stroke
import numpy

# How the quantities of the error budget are labelled.
quantity_labels = {
    "mtotal": "$M_1+M_2$",
    "mratio": "$M_2/M_1$",
    "age_gyr": "Age",
    "meh": "[M/H]",
    "per": "$P_{orb}$",
    "primary_impact_param": "b",
    "eclipse_time": "$T_0$",
    "ecosw": r"$e\cos\omega$",
    "esinw": r"$e\sin\omega$",
    "log_prob": r"$\ln p$",
}
# The same in plain text, for the review page's tables.
quantity_names = {
    "mtotal": "M1+M2",
    "mratio": "M2/M1",
    "age_gyr": "Age",
    "meh": "[M/H]",
    "per": "P_orb",
    "primary_impact_param": "b",
    "eclipse_time": "T0",
    "ecosw": "e cos w",
    "esinw": "e sin w",
    "log_prob": "ln p",
}
# The quantities of the error budget other than the log-probability, as
# expressions of the sampling parameters (for the corner plot of the groups).
quantity_expressions = {
    "mtotal": "mtotal",
    "mratio": "mratio",
    "age_gyr": "age_gyr",
    "meh": "meh",
    "per": "per",
    "primary_impact_param": "primary_impact_param",
    "eclipse_time": "eclipse_time",
    "ecosw": "ecc*cos(radians(w))",
    "esinw": "ecc*sin(radians(w))",
}


def get_corner_expressions():
    """Return the corner plot's quantities as ``<label>=<expression>``."""

    return [
        f"{quantity_labels[quantity]}={expression}"
        for quantity, expression in quantity_expressions.items()
    ]


# The colors of the quantile levels, as in the old convergence figure.
level_colors = {0.1: "tab:orange", 0.5: "tab:brown", 0.9: "tab:cyan"}
# The colors of the groups: tab10, then its lighter versions from tab20.
group_colors = colormaps["tab20"].colors[::2] + colormaps["tab20"].colors[1::2]


def _get_layout(quantities, levels):
    """Return the bar height and position of each (quantity, level)."""

    height = 2 / 3 / len(levels)
    return height, {
        (quantity, level): index + 1 / 6 + height * level_index
        for index, quantity in enumerate(quantities)
        for level_index, level in enumerate(levels)
    }


def _label_quantities(axis, quantities):
    """Label the rows of a panel with the quantities."""

    axis.set_yticks(
        0.5 + numpy.arange(len(quantities)),
        [quantity_labels.get(quantity, quantity) for quantity in quantities],
    )
    axis.set_ylim(0, len(quantities))


def _plot_group(axis, region, attributes, layout, color):
    """Draw one large group's burn-in of each quantile (color in the title)."""

    height, positions = layout
    rows = attributes["convergence"]
    discard = max(row[5] for row in rows)
    steps = min(row[7] for row in rows)
    axis.set_xscale("log")
    finite = [row[6] for row in rows if numpy.isfinite(row[6]) and row[6] > 0]
    axis.set_xlim(0.5 * min(finite + [discard]), 1.3 * (discard + steps))
    axis.axvspan(1e-3, discard, color="grey", zorder=10)
    axis.axvspan(discard, discard + steps, color="black", zorder=10)
    # Walkers that never move both ways have an infinite burn-in: the bar
    # then reaches the edge.
    for quantity, level, *_, burn_in, _ in rows:
        axis.barh(
            positions[quantity, level],
            burn_in if numpy.isfinite(burn_in) else 2 * (discard + steps),
            height=height,
            align="edge",
            zorder=20,
            color=level_colors[level],
        )
    axis.set_title(
        f"group {region} ({attributes['found_by']}), weight "
        f"{attributes['weight']:.3g}\ndiscard {discard:.0f} (grey), "
        f"{steps:.0f} steps (black)",
        fontsize="small",
    )
    axis.add_patch(
        Rectangle(
            (-0.1, 1.03),
            0.08,
            0.08,
            transform=axis.transAxes,
            color=color,
            clip_on=False,
        )
    )


def _get_parts(results):
    """Return each quantile's parts: (region, lower, (fixed, local, draw))."""

    parts = {}
    for quantity, level, region, lower, draw, local, fixed, *_ in results[
        "quantile_parts"
    ]:
        parts.setdefault((quantity, level), []).append(
            (region, lower, (fixed, local, draw))
        )
    return parts


def _plot_pieces(axis, extent, pieces, colors):
    """
    Mark one bar's pieces by group and, within each, by source.

    Args:
        axis:    The axis.

        extent((float, float, float)):    The bar's bottom, height and length
            (its verdict error).

        pieces:    The bar's parts (see `_get_parts()`).

        colors(dict):    The color of each group.
    """

    bottom, height, error = extent
    total = sum(lower for _, lower, _ in pieces)
    start = 0.0
    for region, lower, sources in pieces:
        width = error * lower / total if total > 0 else 0.0
        # Thin black lines where the main chain's, local chain's and draws'
        # parts of this group's piece end.
        cumulative = numpy.cumsum(sources)
        if cumulative[-1] > 0:
            for boundary in cumulative[:-1] / cumulative[-1]:
                if 0 < boundary < 1:
                    axis.plot(
                        [start + width * boundary] * 2,
                        [bottom, bottom + height],
                        color="black",
                        linewidth=0.8,
                        zorder=30,
                    )
        start += width
        # A line in the group's color where its piece ends, with white edges
        # as the bar may have the same color.
        axis.plot(
            [start] * 2,
            [bottom, bottom + height],
            color=colors[region],
            linewidth=3,
            path_effects=[Stroke(linewidth=5, foreground="white"), Normal()],
            zorder=35,
        )


def _plot_errors(axis, results, colors, layout, limits):
    """
    Draw each quantile's error of the combined posterior.

    Args:
        axis:    The axis.

        results(dict):    See `postprocess_results.read_results()`.

        colors(dict):    The color of each group.

        layout:    See `_get_layout()`.

        limits((float, float)):    The error limit, and how many times it the
            axis spans at most (longer bars are labelled with their value).
    """

    height, positions = layout
    parts = _get_parts(results)
    for quantity, level, _, error, error_upper, *_ in results["quantiles"]:
        bottom = positions[quantity, level]
        axis.barh(
            bottom,
            error,
            height=height,
            align="edge",
            color=level_colors[level],
            zorder=20,
        )
        _plot_pieces(
            axis, (bottom, height, error), parts[quantity, level], colors
        )
        # The error with the upper bounds of the regions' log evidences.
        axis.plot(
            [error_upper] * 2,
            [bottom, bottom + height],
            color="red",
            linewidth=1,
            zorder=30,
        )
    axis.axvline(limits[0], color="red", linestyle=":", zorder=25)
    right = min(
        limits[1] * limits[0],
        1.15 * max(limits[0], *(row[4] for row in results["quantiles"])),
    )
    axis.set_xlim(0, right)
    _label_long_bars(axis, results["quantiles"], layout, right)
    axis.set_xlabel("error of the combined CDF at the quantile")


def _label_long_bars(axis, quantiles, layout, right):
    """Write their value on the bars longer than the error axis."""

    height, positions = layout
    for quantity, level, _, error, *_ in quantiles:
        if error > right:
            axis.text(
                0.98 * right,
                positions[quantity, level] + height / 2,
                f"{error:.3g}",
                ha="right",
                va="center",
                fontsize="x-small",
                zorder=40,
            )


def draw_results(results, max_error=0.01, max_axis_errors=5):
    """
    Return the review figure of a post-processed target.

    Args:
        results(dict):    See `postprocess_results.read_results()`.

        max_error(float):    The limit on each quantile's error.

        max_axis_errors(float):    The error axis spans at most this many
            times the limit.

    Returns:
        matplotlib.figure.Figure:    The figure.
    """

    quantities = list(dict.fromkeys(row[0] for row in results["quantiles"]))
    layout = _get_layout(
        quantities, sorted({row[1] for row in results["quantiles"]})
    )
    large = [
        region
        for region, attributes in sorted(results["regions"].items())
        if attributes.get("large")
    ]
    # By group number, as in the corner plot of the groups.
    colors = {
        region: group_colors[region % len(group_colors)]
        for region in results["regions"]
    }
    figure, axes = pyplot.subplots(
        len(large) + 1,
        1,
        figsize=(6.4, 4.0 * (len(large) + 1)),
        squeeze=False,
    )
    for axis, region in zip(axes[:-1, 0], large):
        _plot_group(
            axis, region, results["regions"][region], layout, colors[region]
        )
        _label_quantities(axis, quantities)
    _plot_errors(
        axes[-1, 0], results, colors, layout, (max_error, max_axis_errors)
    )
    _label_quantities(axes[-1, 0], quantities)
    provenance = results["provenance"]
    figure.suptitle(
        fill(f"TIC {provenance['tic_id']}: {provenance['stop_reason']}", 60),
        fontsize="small",
    )
    figure.tight_layout()
    return figure


def get_parameter_summary(results):
    """
    Return the parameter summary the review page shows.

    It has the format of the old summary's table part (see
    `chain_analysis.save_parameter_summary()`): ``quantiles`` (the levels) and
    per parameter its ``best`` value and ``quantiles``, now of the combined
    posterior, with ``converged`` and ``stop_reason`` of the post-processing.
    """

    parameters = results["parameters"]
    provenance = results["provenance"]
    return {
        "converged": bool(provenance["converged"]),
        "stop_reason": str(provenance["stop_reason"]),
        "quantiles": [float(level) for level in parameters["levels"]],
        "parameters": {
            name: {"best": best, "quantiles": quantiles}
            for name, (best, quantiles) in parameters["values"].items()
        },
        "errors": get_error_table(results),
        # For the review's settings form.
        "chain_steps": int(provenance["chain_steps"]),
        "local_chains": [
            {
                "region": int(region),
                "steps": int(attributes.get("local_chain_steps", 0)),
                "verdict": str(attributes.get("local_chain_verdict", "")),
                "discard": int(
                    attributes.get("local_chain_attrs", {}).get("discard", 0)
                ),
                "past_burn_in": bool(
                    attributes.get("local_chain_attrs", {}).get(
                        "log_prob_converged", False
                    )
                ),
            }
            for region, attributes in sorted(results["regions"].items())
            if "local_chain" in attributes
        ],
    }


def get_error_table(results, default_limit=0.01):
    """
    Return each quantile's error by what extending would reduce it.

    Per quantile, from the most to the least expensive to extend: the error
    with unlimited draws and local-chain steps (only more main-chain sampling
    reduces it), with unlimited draws but the current local chains, and the
    current error (the verdict). Each is at least the one before it; one above
    the limit says that cheaper extensions cannot meet it.

    Args:
        results(dict):    See `postprocess_results.read_results()`.

        default_limit(float):    The limit for files that do not record the
            one they used.

    Returns:
        dict:    ``limit``, and ``rows``: per quantity its plain name and,
        per level, the level and the three errors (``main``, ``local``,
        ``draws``).
    """

    sums = {}
    for quantity, level, _, _, _, local, fixed, *_ in results["quantile_parts"]:
        main_sum, local_sum = sums.get((quantity, level), (0.0, 0.0))
        sums[quantity, level] = (main_sum + fixed, local_sum + fixed + local)
    rows = {}
    for quantity, level, _, error, *_ in results["quantiles"]:
        main_sum, local_sum = sums[quantity, level]
        rows.setdefault(quantity, []).append(
            {
                "level": float(level),
                "main": float(numpy.sqrt(main_sum)),
                "local": float(numpy.sqrt(local_sum)),
                "draws": float(error),
            }
        )
    return {
        "limit": float(
            results["provenance"].get("convergence_max_error", default_limit)
        ),
        "rows": [
            {"name": quantity_names.get(quantity, quantity), "levels": levels}
            for quantity, levels in rows.items()
        ],
    }
