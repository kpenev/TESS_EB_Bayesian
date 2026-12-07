"""
The table of the post-processing regions of released targets (TEC-156).

``data/region_weights.tsv`` (git tracked, `paths.region_table`) has one row
per post-processing region of each released target, written when the release
script moves the target from release (8) to finished (9); a target released
again has its rows replaced. It is for judging, over the catalogue, whether
the bridge weights differ from the main chain's fractions, and for which
kinds of region (columns agreed in TEC-142 comment of 2026-12-02, plus the
region's group in the release; TEC-156 comment of 2026-12-06).

The "how it was found" columns (``split_dips``, ``split_crossing_rates``,
``closest_approach``) come from the post-processing file, which holds them
only if written after they were added; they are blank otherwise until
fill_found_details.py fills them in (it redoes the grouping).
"""

import csv
from datetime import date
from os import replace

import numpy

columns = {
    # Identity.
    "tic_id": "the target",
    "region": "the post-processing region",
    "release_group": "its group in the release file (blank: no released "
    "samples)",
    "date": "when the row was written",
    "git_hash": "the code version of the post-processing",
    "large": "whether the main chain samples it",
    "found_by": "whole (a single coarse group), split (step 1a), isolated "
    "(step 1b) or several",
    # Comparison of the bridge weight with the main chain's fraction.
    "chain_fraction": "fraction of the main chain's positions in it",
    "weight": "the bridge weight",
    "log_weight_error_lower": "lower error of ln(weight)",
    "log_weight_error_upper": "upper error of ln(weight)",
    "log_ratio": "ln(weight / chain_fraction)",
    "ratio_sigmas": "log_ratio over the error of ln(weight) toward the chain "
    "fraction (the lower error if log_ratio > 0, else the upper)",
    # The main chain's walkers (positions after the burn-in, thinned).
    "walkers_ever": "walkers with a position in it",
    "median_present": "median over positions of the walkers in it",
    "walkers_staying": "walkers in it at more than half of the positions",
    "relocations_in": "walker moves into it between consecutive positions",
    "relocations_out": "walker moves out of it between consecutive positions",
    # Likelihood of its samples (from its latest start, as released).
    "max_log_prob": "the largest log-probability of its samples",
    "max_log_prob_gap": "the target's largest log-probability (over all "
    "its regions' samples) minus max_log_prob",
    "mean_log_prob": "the mean log-probability of its samples",
    "half_log_det": "half the log-determinant of the covariance of its "
    "samples' positions (sampling coordinates)",
    # How the grouping found it.
    "split_dips": "the density dip of each kept split bounding its coarse "
    "group (split regions)",
    "split_crossing_rates": "walker moves between the halves per position "
    "in the smaller half, of the same splits",
    "closest_approach": "its walkers' closest approach to the other walkers "
    "of their coarse group, relative to their spreads (isolated regions)",
    # Its samples and their cost.
    "samples": "main (main chain) or local (confined local chain)",
    "local_chain_steps": "steps of its local chain",
    "local_chain_verdict": "the local chain's verdict",
    "local_outside_fraction": "fraction of the local chain's proposals that "
    "would have crossed out of the region",
    "local_chain_evaluations": "likelihood evaluations of its local chain "
    "(steps times walkers)",
    "bridge_draws": "likelihood evaluations of its bridge draws (two "
    "reference densities, each with its batches of draws)",
}


def _format(value):
    """Return a value as the table writes it (blank for None)."""

    if value is None:
        return ""
    if isinstance(value, (list, tuple, numpy.ndarray)):
        return ",".join(_format(entry) for entry in value)
    if isinstance(value, (bool, numpy.bool_)):
        return str(bool(value))
    if isinstance(value, (int, numpy.integer)):
        return str(int(value))
    if isinstance(value, (float, numpy.floating)):
        return format(float(value), ".6g")
    return str(value)


def get_walker_columns(in_region):
    """
    Return the walker columns of a region.

    Args:
        in_region(array):    Whether each main-chain position after the
            burn-in is in the region, shape (positions, walkers).

    Returns:
        dict:    ``walkers_ever``, ``median_present``, ``walkers_staying``,
        ``relocations_in`` and ``relocations_out``.
    """

    return {
        "walkers_ever": int(in_region.any(axis=0).sum()),
        "median_present": float(numpy.median(in_region.sum(axis=1))),
        "walkers_staying": int((in_region.mean(axis=0) > 0.5).sum()),
        "relocations_in": int((in_region[1:] & ~in_region[:-1]).sum()),
        "relocations_out": int((~in_region[1:] & in_region[:-1]).sum()),
    }


def get_comparison_columns(attributes):
    """Return the comparison columns of a region from its attributes."""

    log_ratio = numpy.log(attributes["weight"] / attributes["chain_fraction"])
    error = attributes[
        "log_weight_error_lower" if log_ratio > 0 else "log_weight_error_upper"
    ]
    return {
        "chain_fraction": attributes["chain_fraction"],
        "weight": attributes["weight"],
        "log_weight_error_lower": attributes["log_weight_error_lower"],
        "log_weight_error_upper": attributes["log_weight_error_upper"],
        "log_ratio": log_ratio,
        "ratio_sigmas": log_ratio / error,
    }


def get_sample_columns(attributes, bridge_draws):
    """Return the columns about a region's samples and their cost."""

    columns_found = {
        "samples": "local" if "local_chain" in attributes else "main",
        "bridge_draws": 2 * int(attributes["draw_batches"]) * bridge_draws,
    }
    if "local_chain" in attributes:
        chain_attrs = attributes["local_chain_attrs"]
        steps = int(attributes["local_chain_steps"])
        columns_found.update(
            local_chain_steps=steps,
            local_chain_verdict=attributes["local_chain_verdict"],
            local_outside_fraction=chain_attrs.get("outside_fraction"),
            local_chain_evaluations=steps * int(chain_attrs["nwalkers"]),
        )
    return columns_found


def get_region_rows(results, labels, region_samples, groups, bridge_draws):
    """
    Return the table rows of a target's regions.

    Args:
        results(dict):    The post-processing results (see
            `postprocess_results.read_results()`); each region's attributes
            include ``local_chain_attrs`` if it has a local chain.

        labels(array):    The region of each main-chain position after the
            burn-in, shape (positions, walkers).

        region_samples(dict):    Each region's samples from its latest start
            (see `prepare_sample_release.get_region_samples()`): positions,
            shape (samples, parameters), and log-probabilities.

        groups([dict]):    The groups of the release (see
            `prepare_sample_release.get_groups()`).

        bridge_draws(int):    The draws per batch from each reference
            density of the bridge.

    Returns:
        [dict]:    One row per region, in region order, with every column.
    """

    provenance = results["provenance"]
    release_groups = {group["region"]: group["group"] for group in groups}
    target_max = max(
        float(numpy.max(log_prob)) for _, log_prob in region_samples.values()
    )
    rows = []
    for region in sorted(results["regions"]):
        attributes = results["regions"][region]
        positions, log_prob = region_samples[region]
        row = dict.fromkeys(columns)
        row.update(
            tic_id=int(provenance["tic_id"]),
            region=region,
            release_group=release_groups.get(region),
            date=date.today().isoformat(),
            git_hash=provenance["git_hash"],
            large=attributes["large"],
            found_by=attributes["found_by"],
            max_log_prob=float(numpy.max(log_prob)),
            max_log_prob_gap=target_max - float(numpy.max(log_prob)),
            mean_log_prob=float(numpy.mean(log_prob)),
            half_log_det=0.5
            * numpy.linalg.slogdet(numpy.cov(positions, rowvar=False))[1],
            split_dips=attributes.get("split_dips"),
            split_crossing_rates=attributes.get("split_crossing_rates"),
            closest_approach=attributes.get("closest_approach"),
        )
        row.update(get_comparison_columns(attributes))
        row.update(get_walker_columns(labels == region))
        row.update(get_sample_columns(attributes, bridge_draws))
        rows.append(row)
    return rows


def read_table(fname):
    """
    Return the rows of the table, as strings by column name.

    Raises:
        ValueError:    If the file's columns are not `columns`.
    """

    try:
        with open(fname, "r", encoding="utf-8", newline="") as table:
            reader = csv.DictReader(table, delimiter="\t")
            rows = list(reader)
            found = reader.fieldnames
    except FileNotFoundError:
        return []
    if found != list(columns):
        raise ValueError(
            f"{fname} has the columns {found}, expected {list(columns)}."
        )
    return rows


def write_table(fname, rows):
    """
    Write the table, sorted by target and region, replacing it atomically.

    Args:
        fname(str):    The table.

        rows([dict]):    Its rows, by column name (values as `read_table()`
            returns them, or as `get_region_rows()` does).
    """

    rows = [{name: _format(row[name]) for name in columns} for row in rows]
    rows.sort(key=lambda row: (int(row["tic_id"]), int(row["region"])))
    temporary_fname = fname + ".new"
    with open(temporary_fname, "w", encoding="utf-8", newline="") as table:
        writer = csv.DictWriter(table, fieldnames=list(columns), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    replace(temporary_fname, fname)


def replace_target_rows(fname, tic_id, rows):
    """Replace a target's rows in the table by the given rows."""

    write_table(
        fname,
        [row for row in read_table(fname) if int(row["tic_id"]) != tic_id]
        + rows,
    )
