#!/usr/bin/env python3
"""
Find the targets whose regions change with placed split boundaries (TEC-164).

For each post-processed target (status 6, 8 or 9 in the review table, with a
post-processing file for its current chain), the grouping and the region
rule are redone from the main chain with the current code and the stored
burn-in, thinning and seed, and the regions compared with the stored ones.
Identical regions mean the stored results stand; any difference sends the
target back for post-processing (TEC-164 comment of 2026-12-16). The stored
results' code version is recorded with the outcome: for results from before
TEC-161 (959fa5a), a difference may come from older grouping code rather
than from TEC-164.

One JSON line per target is appended to the output file; targets already in
it are skipped, so a stopped run resumes. Errors are recorded, not raised.
With --part, the targets are shared between several processes, each with
its own output file.

Run from scripts/ with the scripts directory added to PYTHONPATH.
"""

from argparse import ArgumentParser
from collections import Counter
import json
import logging
from os import path
import sqlite3
from time import perf_counter
import traceback

import h5py
import numpy

from bui.db_interface import db_fname
from main_chain import MainChain
from paths import postprocess as postprocess_fname, samples as samples_fname
from postprocess import (
    find_discarded_groups,
    get_move_rates,
    parse_command_line,
)
from postprocess_results import read_results
from regions import build_region_rule
from walker_groups import find_groups


def parse_arguments():
    """Return the command line arguments."""

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", help="The JSON lines file to append to.")
    parser.add_argument(
        "--tic-ids",
        type=int,
        nargs="+",
        help="Only these targets (default: all post-processed ones).",
    )
    parser.add_argument(
        "--part",
        type=int,
        nargs=2,
        default=(0, 1),
        metavar=("INDEX", "NUM_PARTS"),
        help="Only every NUM_PARTS-th target, starting with the INDEX-th "
        "(from 0); default: all.",
    )
    return parser.parse_args()


def get_targets(review_table="sample_prsa", statuses=(6, 8, 9)):
    """Return the post-processed targets whose results are for their chain."""

    with sqlite3.connect(f"file:{db_fname}?mode=ro", uri=True) as database:
        candidates = [
            tic_id
            for (tic_id,) in database.execute(
                f"SELECT id FROM {review_table} WHERE status IN "
                f"({', '.join('?' * len(statuses))}) ORDER BY id",
                statuses,
            )
        ]
    targets = []
    for tic_id in candidates:
        results_fname = postprocess_fname.format(tic_id=tic_id)
        chain_fname = samples_fname.format(tic_id=tic_id)
        if not (path.exists(results_fname) and path.exists(chain_fname)):
            continue
        with h5py.File(results_fname, "r") as results:
            results_steps = results.attrs.get("chain_steps")
        with h5py.File(chain_fname, "r") as chain:
            if results_steps == chain["mcmc"].attrs["iteration"]:
                targets.append(tic_id)
    return targets


def get_config(tic_id):
    """Return post-processing's configuration as the stored run used it."""

    with h5py.File(postprocess_fname.format(tic_id=tic_id), "r") as results:
        provenance = dict(results.attrs)
    return parse_command_line(
        [
            str(tic_id),
            "--burn-in",
            str(provenance["burn_in"]),
            "--thin",
            str(provenance["thin"]),
            "--seed",
            str(provenance["seed"]),
        ]
    )


def regroup(main_chain, config):
    """Return the grouping and the region rule, as post-processing makes."""

    grouping = find_groups(main_chain.positions, main_chain.log_prob, config)
    discarded = find_discarded_groups(
        grouping[0],
        get_move_rates(main_chain.backend, config.burn_in),
        config,
    ).union(grouping[3])
    rule = build_region_rule(
        main_chain,
        {
            "splits": grouping[2],
            "coarse_labels": grouping[1],
            "labels": grouping[0],
            "discarded": discarded,
            "excursions": grouping[5],
        },
        config,
    )[0]
    return grouping, rule


def describe_splits(grouping):
    """Return the kept splits: groups, boundary offset and crossing rate."""

    return [
        [
            split["group"],
            split["new_group"],
            float(split["classifier"]["offset"]),
            float(split["crossing_rate"]),
        ]
        for split in grouping[2]
        if split["kept"]
    ]


def check_replay(rule, main_chain, num_points=2000):
    """Return how many random positions in regions the rule misclassifies."""

    regions = rule.large_regions + rule.small_regions
    in_regions = numpy.flatnonzero(numpy.isin(rule.labels, regions).ravel())
    chosen = numpy.random.default_rng(0).choice(
        in_regions, min(num_points, in_regions.size), replace=False
    )
    points = main_chain.positions.reshape(-1, main_chain.positions.shape[-1])
    return int(
        (rule.classify(points[chosen]) != rule.labels.ravel()[chosen]).sum()
    )


def compare(tic_id):
    """Return the comparison of one target's regions (see the docstring)."""

    start = perf_counter()
    config = get_config(tic_id)
    main_chain = MainChain(config)
    stored = read_results(
        postprocess_fname.format(tic_id=tic_id),
        main_chain.backend.iteration,
    )
    stored_labels = numpy.asarray(stored["labels"])
    grouping, rule = regroup(main_chain, config)
    changed = stored_labels != rule.labels
    return {
        "tic_id": tic_id,
        "stored_git_hash": str(stored["provenance"]["git_hash"]),
        "unchanged": not changed.any(),
        "changed_positions": int(changed.sum()),
        "changed_walkers": numpy.flatnonzero(changed.any(axis=0)).tolist(),
        "moves": {
            f"{before}->{after}": count
            for (before, after), count in Counter(
                zip(
                    stored_labels[changed].tolist(),
                    rule.labels[changed].tolist(),
                )
            ).items()
        },
        "regions_before": sorted(stored["regions"]),
        "regions_after": sorted(rule.large_regions + rule.small_regions),
        "splits_after": describe_splits(grouping),
        "replay_mismatches": check_replay(rule, main_chain),
        "seconds": round(perf_counter() - start),
    }


def main():
    """Compare every target not yet in the output file."""

    arguments = parse_arguments()
    done = set()
    if path.exists(arguments.output):
        with open(arguments.output, encoding="ascii") as output:
            done = {json.loads(line)["tic_id"] for line in output}
    index, num_parts = arguments.part
    targets = (arguments.tic_ids or get_targets())[index::num_parts]
    for tic_id in targets:
        if tic_id in done:
            continue
        try:
            result = compare(tic_id)
        except (OSError, KeyError, ValueError, RuntimeError):
            result = {"tic_id": tic_id, "error": traceback.format_exc()}
        with open(arguments.output, "a", encoding="ascii") as output:
            output.write(json.dumps(result) + "\n")
        logging.info(
            "TIC %d done (%d of %d).",
            tic_id,
            targets.index(tic_id) + 1,
            len(targets),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("hacked_emcee_hdf5_backend").setLevel(logging.WARNING)
    main()
