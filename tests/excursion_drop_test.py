#!/usr/bin/env python3
"""
Validate dropping the excursions in small regions (TEC-161).

On TIC 27915909 (the case that motivated it), redo the grouping and the
region rule from the main chain and check the criteria fixed beforehand
(TEC-161 comments of 2026-12-14):

1.  Region 1 drops its 483 old positions (age above 0.1 Gyr) and region 2
    its 64 excursion positions (walkers 43, 221 and 237); no other position
    changes region.
2.  rule.classify() on 20000 random main-chain positions in regions returns
    their labels.
3.  How each region was found is unchanged from the stored results.
4.  Neither small region has a position older than 0.1 Gyr, so neither local
    chain can be seeded there.
5.  For each large region r, the dropped positions that would otherwise
    belong to it are at most 0.001 of the posterior: f_r w_r <= 0.001, with
    the weights of the stored results (the new ones need a full run).

Run from scripts/ with the scripts directory added to PYTHONPATH; needs the
target's samples and post-processing files.
"""

import logging
import sys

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
from sample_params import SampleParams
from walker_groups import find_groups, get_found_by

TIC_ID = 27915909
OLD_AGE = 0.1
EXCURSION_WALKERS = (43, 221, 237)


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


def get_expected_drops(old_labels, age):
    """Return the positions criterion 1 expects to be dropped."""

    expected = (old_labels == 1) & (age > OLD_AGE)
    for walker in EXCURSION_WALKERS:
        expected[:, walker] |= old_labels[:, walker] == 2
    return expected


def main():
    """Run the checks; exit with 1 if any fails."""

    config = get_config(TIC_ID)
    main_chain = MainChain(config)
    stored = read_results(
        postprocess_fname.format(tic_id=TIC_ID), main_chain.backend.iteration
    )
    grouping = find_groups(main_chain.positions, main_chain.log_prob, config)
    old_labels = grouping[0]
    if not numpy.array_equal(old_labels, numpy.asarray(stored["labels"])):
        sys.exit("The grouping redone differs from the stored one: stopping.")
    discarded = find_discarded_groups(
        old_labels, get_move_rates(main_chain.backend, config.burn_in), config
    ).union(grouping[3])
    rule, dropped_fractions = build_region_rule(
        main_chain,
        {
            "splits": grouping[2],
            "coarse_labels": grouping[1],
            "labels": old_labels,
            "discarded": discarded,
            "excursions": grouping[5],
        },
        config,
    )
    regions = rule.large_regions + rule.small_regions
    age = main_chain.backend.get_blobs(
        discard=config.burn_in, thin=config.thin
    )[..., SampleParams._fields.index("age_gyr")]
    dropped = ~numpy.isin(rule.labels, regions) & numpy.isin(
        old_labels, regions
    )
    expected = get_expected_drops(old_labels, age)
    changed = (old_labels != rule.labels) & ~dropped
    results = [
        report(
            "1. dropped positions",
            numpy.array_equal(dropped, expected) and not changed.any(),
            f"{dropped.sum()} dropped (expected {expected.sum()}), from "
            "regions "
            f"{dict(zip(*numpy.unique(old_labels[dropped], return_counts=True)))}"
            f"; {changed.sum()} other positions changed region",
        )
    ]
    in_regions = numpy.flatnonzero(numpy.isin(rule.labels, regions).ravel())
    chosen = numpy.random.default_rng(0).choice(
        in_regions, 20000, replace=False
    )
    points = main_chain.positions.reshape(-1, main_chain.positions.shape[-1])
    mismatched = rule.classify(points[chosen]) != rule.labels.ravel()[chosen]
    results.append(
        report(
            "2. the rule reproduces the labels",
            not mismatched.any(),
            f"{mismatched.sum()} of {chosen.size} positions classified "
            "differently from their labels",
        )
    )
    found = {
        region: get_found_by(region, *grouping[:2])
        for region in stored["regions"]
    }
    expected_found = {
        region: attributes["found_by"]
        for region, attributes in stored["regions"].items()
    }
    results.append(
        report("3. found_by unchanged", found == expected_found, f"{found}")
    )
    old_in_small = {
        region: int(((rule.labels == region) & (age > OLD_AGE)).sum())
        for region in rule.small_regions
    }
    results.append(
        report(
            "4. no old position in a small region",
            not any(old_in_small.values()),
            f"positions older than {OLD_AGE} Gyr: {old_in_small}",
        )
    )
    dropped_mass = {
        region: fraction * stored["regions"][region]["weight"]
        for region, fraction in dropped_fractions.items()
    }
    results.append(
        report(
            "5. dropped mass within the limit",
            all(
                mass <= config.max_dropped_mass
                for mass in dropped_mass.values()
            ),
            f"f_r w_r by large region: {dropped_mass} (limit "
            f"{config.max_dropped_mass}); f_r: {dropped_fractions}",
        )
    )
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("hacked_emcee_hdf5_backend").setLevel(logging.WARNING)
    main()
