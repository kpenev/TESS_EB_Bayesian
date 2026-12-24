#!/usr/bin/env python3
"""
Validate split boundaries placed where walkers cross least on TIC 3816260.

The case that motivated TEC-164: 1a split region 0 from region 2 at the
2-means midpoint, inside mode 2's tail, so region 0 held positions of
walkers 90, 99, 121, 184 and 213 there. Regroup from the main chain and
check the criteria fixed beforehand (TEC-164 comment of 2026-12-16):

1.  No position of region 0's core walkers (13, 17, 23, 24, 243) or of
    walker 238 changes region.
2.  Walkers 90, 99, 121, 184 and 213 have no position left in region 0.
3.  The 0-vs-2 split's boundary lies inside the longest stretch between the
    halves' means with no main-chain position of the group split.
4.  Its crossing rate is below the stored one, and it is still kept.
5.  rule.classify() on 20000 random main-chain positions in regions returns
    their labels.
6.  Every other change is reported, not judged.

First the grouping is redone with every boundary at its 2-means midpoint
(the code before TEC-164); it must reproduce the stored regions, so that the
comparison is with what the stored results were built on.

Run from scripts/ with the scripts directory added to PYTHONPATH; needs the
target's samples and post-processing files.
"""

from collections import Counter
import logging
import sys
from time import perf_counter
from unittest.mock import patch

import h5py
import numpy

from main_chain import MainChain
from paths import postprocess as postprocess_fname
from postprocess import (
    find_discarded_groups,
    get_move_rates,
    parse_command_line,
)
from postprocess_results import read_results
from regions import build_region_rule
from split_boundary import project
from walker_groups import find_groups

target_tic = 3816260
core_walkers = (13, 17, 23, 24, 243, 238)
tail_walkers = (90, 99, 121, 184, 213)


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


def report(name, passed, detail):
    """Print one criterion's outcome and return whether it passed."""

    print(f"{'PASS' if passed else 'FAIL'}: {name}: {detail}")
    return passed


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


def find_split(grouping, labels):
    """Return the kept split between regions 0 and 2, and its group."""

    coarse = {int(grouping[1][labels == region][0]) for region in (0, 2)}
    for split in grouping[2]:
        if split["kept"] and {split["group"], split["new_group"]} == coarse:
            return split, numpy.isin(grouping[1], list(coarse))
    return None, None


def get_empty_stretch(split, positions, selected):
    """Return the longest stretch between the means with no position."""

    classifier = split["classifier"]
    offsets = project(
        (positions[selected] - classifier["mean"]) / classifier["scale"],
        classifier["kmeans"].cluster_centers_,
    )
    edges = numpy.unique(
        numpy.concatenate(([0.0, 1.0], offsets[(offsets > 0) & (offsets < 1)]))
    )
    longest = numpy.argmax(numpy.diff(edges))
    return edges[longest], edges[longest + 1]


def check_split(grouping, labels, main_chain, stored_rate):
    """Check criteria 3 and 4; return their outcomes."""

    split, selected = find_split(grouping, labels)
    if split is None:
        return [report("3-4. the 0-vs-2 split", False, "not found")]
    low, high = get_empty_stretch(split, main_chain.positions, selected)
    offset = split["classifier"]["offset"]
    return [
        report(
            "3. boundary in the empty stretch",
            low < offset < high,
            f"offset {offset:.4f}, longest empty stretch {low:.4f} to "
            f"{high:.4f}",
        ),
        report(
            "4. fewer crossings, still kept",
            split["crossing_rate"] < stored_rate and split["kept"],
            f"crossing rate {split['crossing_rate']:.3g} (stored "
            f"{stored_rate:.3g}), kept {split['kept']}",
        ),
    ]


def check_walkers(old, new):
    """Check criteria 1, 2 and 6; return the outcomes of 1 and 2."""

    changed = old != new
    results = [
        report(
            "1. core walkers unchanged",
            not changed[:, core_walkers].any(),
            "changed positions by walker: "
            + str(
                {
                    walker: int(changed[:, walker].sum())
                    for walker in core_walkers
                }
            ),
        ),
        report(
            "2. tail walkers out of region 0",
            not (new[:, tail_walkers] == 0).any(),
            "positions in region 0 by walker (before -> after): "
            + str(
                {
                    walker: (
                        int((old[:, walker] == 0).sum()),
                        int((new[:, walker] == 0).sum()),
                    )
                    for walker in tail_walkers
                }
            ),
        ),
    ]
    moves = Counter(zip(old[changed].tolist(), new[changed].tolist()))
    walkers = numpy.flatnonzero(changed.any(axis=0))
    print(
        f"6. all changes: {int(changed.sum())} positions, (before, after) "
        f"region: {dict(moves)}; walkers {walkers.tolist()}"
    )
    return results


def check_replay(rule, main_chain):
    """Check criterion 5; return its outcome."""

    regions = rule.large_regions + rule.small_regions
    in_regions = numpy.flatnonzero(numpy.isin(rule.labels, regions).ravel())
    chosen = numpy.random.default_rng(0).choice(
        in_regions, 20000, replace=False
    )
    points = main_chain.positions.reshape(-1, main_chain.positions.shape[-1])
    mismatched = rule.classify(points[chosen]) != rule.labels.ravel()[chosen]
    return report(
        "5. the rule reproduces the labels",
        not mismatched.any(),
        f"{mismatched.sum()} of {chosen.size} positions classified "
        "differently from their labels",
    )


def main():
    """Run the checks; exit with 1 if any fails."""

    config = get_config(target_tic)
    start = perf_counter()
    main_chain = MainChain(config)
    stored = read_results(
        postprocess_fname.format(tic_id=target_tic),
        main_chain.backend.iteration,
    )
    loaded = perf_counter()
    with patch("walker_groups.place_boundary", return_value=0.5):
        old_rule = regroup(main_chain, config)[1]
    regrouped = perf_counter()
    if not numpy.array_equal(old_rule.labels, numpy.asarray(stored["labels"])):
        sys.exit("The midpoint regrouping differs from the stored regions.")
    grouping, rule = regroup(main_chain, config)
    print(
        f"Times: loading {loaded - start:.0f} s, midpoint regrouping "
        f"{regrouped - loaded:.0f} s, regrouping "
        f"{perf_counter() - regrouped:.0f} s."
    )
    results = check_walkers(old_rule.labels, rule.labels)
    results.extend(
        check_split(
            grouping,
            rule.labels,
            main_chain,
            stored["regions"][2]["split_crossing_rates"][0],
        )
    )
    results.append(check_replay(rule, main_chain))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("hacked_emcee_hdf5_backend").setLevel(logging.WARNING)
    main()
