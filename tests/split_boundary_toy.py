#!/usr/bin/env python3
"""
Validate where step 1a splits groups of walkers (TEC-164).

Toys with the criteria fixed beforehand (TEC-164 comments of 2026-12-16 and
2026-12-17): 5 parameters, walkers as independent AR(1) processes with
Gaussian stationary distributions, 2000 steps. A wide mode W (240 walkers,
mean 0, sd (3, 1, 1, 1, 1)) and a narrow mode N (16 walkers, mean (15, 0, 0,
0, 0), sd 0.5); no walker changes mode. `_bisect()` with the post-processing
defaults, seed 0. Mislabelled positions are W's on N's side and N's on W's.

1.  The toy reproduces the problem: the first split returned, labelled at its
    2-means midpoint, mislabels at least 1000 positions.
2.  With the placed boundary the same split mislabels at most 5% of that.
3.  The placed boundary lies between the midpoint and N's mean.
4.  Replay: `in_second_half()` on 20000 random positions reproduces the
    split's labels.
5.  One mode (256 walkers, N(0, I)): for 2-means runs with seeds 0 to 9,
    `place_boundary()` finds no gap.
6.  The same for one mode that mixes slowly (AR(1) correlation 0.999 instead
    of 0.9, so about half the window to forget a position).
7.  N next to W, with W mixing slowly (0.999): criterion 2.

Run from scripts/ with the scripts directory added to PYTHONPATH.
"""

import sys
from types import SimpleNamespace

import numpy
from sklearn.cluster import KMeans

from split_boundary import in_second_half, place_boundary, project
from walker_groups import _bisect

num_steps = 2000
narrow_mean = (15.0, 0.0, 0.0, 0.0, 0.0)
# The post-processing defaults of the 1a options.
CONFIG = SimpleNamespace(
    group_max_crossing_ratio=0.2,
    group_kmeans_restarts=50,
    group_kmeans_max_iterations=10000,
)


def simulate(rng, means, sds, num_walkers, correlation=0.9):
    """
    Return the positions of walkers moving as independent AR(1) processes.

    Each starts from the stationary distribution, a Gaussian with the given
    means and standard deviations per parameter.

    Returns:
        array:    Shape (steps, walkers, parameters).
    """

    means = numpy.asarray(means, dtype=float)
    noise = rng.standard_normal((num_steps, num_walkers, means.size))
    deviations = numpy.empty_like(noise)
    deviations[0] = noise[0]
    for step in range(1, num_steps):
        deviations[step] = (
            correlation * deviations[step - 1]
            + numpy.sqrt(1.0 - correlation**2) * noise[step]
        )
    return means + numpy.asarray(sds, dtype=float) * deviations


def report(name, passed, detail):
    """Print one criterion's outcome and return whether it passed."""

    print(f"{'PASS' if passed else 'FAIL'}: {name}: {detail}")
    return passed


def count_mislabelled(in_second, in_narrow):
    """Return the positions on the other mode's side of a split."""

    narrow_side = in_second if in_second[in_narrow].mean() > 0.5 else ~in_second
    return int((narrow_side != in_narrow).sum())


def split_two_modes(wide_correlation):
    """
    Split the toy with the modes W and N.

    Args:
        wide_correlation(float):    The AR(1) correlation of W's walkers.

    Returns:
        (array, array, dict or None, float):    The walker positions, which
        of them are N's, the first split `_bisect()` returns (None if none),
        and the lowest crossing ratio.
    """

    rng = numpy.random.default_rng(0)
    positions = numpy.concatenate(
        [
            simulate(
                rng,
                numpy.zeros(5),
                (3.0, 1.0, 1.0, 1.0, 1.0),
                240,
                wide_correlation,
            ),
            simulate(rng, narrow_mean, numpy.full(5, 0.5), 16),
        ],
        axis=1,
    )
    selected = numpy.ones(positions.shape[:2], dtype=bool)
    in_narrow = numpy.zeros(selected.shape, dtype=bool)
    in_narrow[:, 240:] = True
    splits, lowest_ratio = _bisect(
        positions, selected, 0, numpy.random.default_rng(0), CONFIG
    )
    return positions, in_narrow, splits[0] if splits else None, lowest_ratio


def check_two_modes():
    """Check criteria 1 to 4; return their outcomes."""

    positions, in_narrow, split, lowest_ratio = split_two_modes(0.9)
    if split is None:
        return [report("1-4. a split", False, f"lowest ratio {lowest_ratio}")]
    classifier = split["classifier"]
    points = positions.reshape(-1, positions.shape[-1])
    midpoint = count_mislabelled(
        in_second_half(dict(classifier, offset=0.5), points).reshape(
            in_narrow.shape
        ),
        in_narrow,
    )
    placed = count_mislabelled(split["in_second"], in_narrow)
    narrow_offset = project(
        (numpy.array([narrow_mean]) - classifier["mean"]) / classifier["scale"],
        classifier["kmeans"].cluster_centers_,
    )[0]
    chosen = numpy.random.default_rng(1).choice(
        points.shape[0], 20000, replace=False
    )
    replayed = in_second_half(classifier, points[chosen])
    return [
        report(
            "1. the midpoint mislabels",
            midpoint >= 1000,
            f"{midpoint} positions mislabelled at the midpoint",
        ),
        report(
            "2. the placed boundary mislabels few",
            placed <= 0.05 * midpoint,
            f"{placed} positions mislabelled (limit {0.05 * midpoint:.0f})",
        ),
        report(
            "3. boundary between the midpoint and N's mean",
            min(0.5, narrow_offset)
            < classifier["offset"]
            < max(0.5, narrow_offset),
            f"offset {classifier['offset']:.4f}, N's mean at "
            f"{narrow_offset:.4f}",
        ),
        report(
            "4. replay",
            numpy.array_equal(replayed, split["in_second"].reshape(-1)[chosen]),
            f"{int((replayed != split['in_second'].reshape(-1)[chosen]).sum())}"
            f" of {chosen.size} positions replayed differently",
        ),
    ]


def check_one_mode(name, correlation):
    """Check that one mode has no gap (criteria 5, 6); return the outcome."""

    positions = simulate(
        numpy.random.default_rng(2),
        numpy.zeros(5),
        numpy.ones(5),
        256,
        correlation,
    )
    selected = numpy.ones(positions.shape[:2], dtype=bool)
    points = positions.reshape(-1, positions.shape[-1])
    points = (points - points.mean(axis=0)) / points.std(axis=0)
    placed = [
        place_boundary(
            points,
            selected,
            KMeans(n_clusters=2, n_init=1, random_state=seed)
            .fit(points)
            .cluster_centers_,
            CONFIG.group_max_crossing_ratio,
        )
        for seed in range(10)
    ]
    return report(
        name,
        all(offset is None for offset, _ in placed),
        "lowest crossing ratios "
        + ", ".join(f"{ratio:.2f}" for _, ratio in placed),
    )


def check_slow_wide_mode(max_mislabelled):
    """Check criterion 7; return its outcome."""

    _, in_narrow, split, lowest_ratio = split_two_modes(0.999)
    mislabelled = (
        None
        if split is None
        else count_mislabelled(split["in_second"], in_narrow)
    )
    return report(
        "7. N found next to a slowly mixing W",
        mislabelled is not None and mislabelled <= max_mislabelled,
        f"{mislabelled} positions mislabelled (limit {max_mislabelled}), "
        f"lowest crossing ratio {lowest_ratio:.2g}",
    )


def main():
    """Run the checks; exit with 1 if any fails."""

    results = check_two_modes()
    results.append(check_one_mode("5. one mode", 0.9))
    results.append(check_one_mode("6. one slowly mixing mode", 0.999))
    results.append(check_slow_wide_mode(250))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
