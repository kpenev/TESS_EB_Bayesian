#!/usr/bin/env python3
"""
Validate where step 1a splits groups of walkers (TEC-164).

Toys with the criteria fixed beforehand (TEC-164 comments of 2026-12-16 and
2026-12-17): 5 parameters, walkers as independent AR(1) processes with
Gaussian stationary distributions, 2000 steps. A wide mode W (240 walkers,
mean 0, sd (3, 1, 1, 1, 1)) and a narrow mode N (16 walkers, mean (15, 0, 0,
0, 0), sd 0.5); no walker changes mode. `_bisect()` with the post-processing
defaults, seed 0. Mislabelled positions are W's on N's side and N's on W's.

1.  The toy reproduces the problem: the first split returned that is along a
    2-means line, labelled at its midpoint, mislabels at least 1000 positions.
2.  With the placed boundary the same split mislabels at most 5% of that.
3.  The placed boundary lies between the midpoint and N's mean.
4.  Replay: `in_second_half()` on 20000 random positions reproduces the
    split's labels.
5.  One mode (256 walkers, N(0, I)): for 2-means runs with seeds 0 to 9,
    `find_boundaries()` finds no gap.
6.  The same for one mode that mixes slowly (AR(1) correlation 0.999 instead
    of 0.9, so about half the window to forget a position).
7.  N next to W, with W mixing slowly (0.999): criterion 2.
8.  One mode (256 walkers, sd (3, 1, 1, 1, 1)) whose walkers try only 1 in 20
    moves where the first parameter is above 2, so are slow on that side:
    criterion 5, although the plane there is crossed less than 0.1 times as
    often as the center of the larger side, both per position.
9.  A walker that never moves, at N's mean, next to W: the split has it, and
    only it, on one side.
10. Along the line from W's mean through N's to a walker that never moves
    beyond N: `find_boundaries()` returns two boundaries, one with W and one
    with only that walker on one side, but for at most 0.01 walkers of W.

Run from scripts/ with the scripts directory added to PYTHONPATH.
"""

import sys
from types import SimpleNamespace

import numpy
from sklearn.cluster import KMeans

from split_boundary import find_boundaries, in_second_half, project
from walker_groups import _bisect

num_steps = 2000
narrow_mean = (15.0, 0.0, 0.0, 0.0, 0.0)
# The post-processing defaults of the 1a options.
CONFIG = SimpleNamespace(
    group_max_crossing_ratio=0.1,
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


def simulate_slow_side(rng, num_walkers, slow_above=2.0, slowdown=20.0):
    """
    Return positions of one mode with walkers that are slow on one side.

    Metropolis moves in a Gaussian with standard deviations (3, 1, 1, 1, 1).
    A move is tried with the lower of the probabilities at its two ends, 1 or
    1 / ``slowdown`` if the first parameter is above ``slow_above``, so the
    stationary distribution stays the Gaussian.

    Returns:
        array:    Shape (steps, walkers, parameters).
    """

    sds = numpy.array([3.0, 1.0, 1.0, 1.0, 1.0])
    positions = numpy.empty((num_steps, num_walkers, sds.size))
    positions[0] = sds * rng.standard_normal((num_walkers, sds.size))
    for step in range(1, num_steps):
        old = positions[step - 1]
        new = old + 0.8 * sds * rng.standard_normal(old.shape)
        log_ratio = 0.5 * ((old / sds) ** 2 - (new / sds) ** 2).sum(axis=1)
        slow = numpy.maximum(old[:, 0], new[:, 0]) > slow_above
        accept = rng.random(num_walkers) < numpy.exp(
            numpy.minimum(log_ratio, 0.0)
        ) * numpy.where(slow, 1.0 / slowdown, 1.0)
        positions[step] = numpy.where(accept[:, None], new, old)
    return positions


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
        of them are N's, the first split along a 2-means line `_bisect()`
        returns (None if none), and the lowest crossing ratio.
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
    split = next((split for split in splits if not split["is_slow"]), None)
    return positions, in_narrow, split, lowest_ratio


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
        classifier["line"],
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


def check_one_mode(name, positions):
    """Check that one mode has no gap (criteria 5, 6, 8); return the outcome."""

    selected = numpy.ones(positions.shape[:2], dtype=bool)
    points = positions.reshape(-1, positions.shape[-1])
    points = (points - points.mean(axis=0)) / points.std(axis=0)
    placed = [
        find_boundaries(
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
        not any(boundaries for boundaries, _ in placed),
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


def get_crossing_rate(values, plane):
    """Return the crossings of a plane per position on its smaller side."""

    above = values > plane
    return (above[1:] != above[:-1]).sum() / min(above.sum(), (~above).sum())


def check_slow_side():
    """Check criterion 8; return its outcomes."""

    positions = simulate_slow_side(numpy.random.default_rng(3), 256)
    values = positions[:, :, 0]
    larger = values[values <= 2.0]
    center = numpy.median(larger)
    crossed = (values[1:] > center) != (values[:-1] > center)
    ratio = get_crossing_rate(values, 2.0) / (
        crossed.sum() / (0.5 * larger.size)
    )
    return [
        report(
            "8. the slow side looks like a gap from the larger side",
            ratio < 0.1,
            f"crossing ratio to the larger side only {ratio:.3f}",
        ),
        check_one_mode("8. one mode, slow on one side", positions),
    ]


def check_frozen_walker():
    """Check criterion 9; return its outcome."""

    positions = simulate(
        numpy.random.default_rng(4),
        numpy.zeros(5),
        (3.0, 1.0, 1.0, 1.0, 1.0),
        241,
    )
    positions[:, 240] = narrow_mean
    is_frozen = numpy.zeros(positions.shape[:2], dtype=bool)
    is_frozen[:, 240] = True
    splits, lowest_ratio = _bisect(
        positions,
        numpy.ones(is_frozen.shape, dtype=bool),
        0,
        numpy.random.default_rng(0),
        CONFIG,
    )
    mislabelled = [
        count_mislabelled(split["in_second"], is_frozen) for split in splits
    ]
    return report(
        "9. a walker that never moves is separated",
        0 in mislabelled,
        f"positions mislabelled by each split {mislabelled}, lowest crossing "
        f"ratio {lowest_ratio:.2g}",
    )


def check_two_gaps():
    """Check criterion 10; return its outcome."""

    rng = numpy.random.default_rng(5)
    far = (25.0, 0.0, 0.0, 0.0, 0.0)
    positions = numpy.concatenate(
        [
            simulate(rng, numpy.zeros(5), (3.0, 1.0, 1.0, 1.0, 1.0), 239),
            simulate(rng, narrow_mean, numpy.full(5, 0.5), 16),
            numpy.full((num_steps, 1, 5), far),
        ],
        axis=1,
    )
    line = numpy.array([numpy.zeros(5), far])
    points = positions.reshape(-1, 5)
    boundaries = find_boundaries(
        points,
        numpy.ones(positions.shape[:2], dtype=bool),
        line,
        CONFIG.group_max_crossing_ratio,
    )[0]
    beyond = sorted(
        int((project(points, line) > offset).sum()) / num_steps
        for offset, _ in boundaries
    )
    return report(
        "10. both gaps along a line are found",
        len(beyond) == 2 and numpy.allclose(beyond, [1, 17], rtol=0, atol=0.01),
        f"walkers beyond each boundary {beyond}",
    )


def main():
    """Run the checks; exit with 1 if any fails."""

    results = check_two_modes()
    for name, correlation in (
        ("5. one mode", 0.9),
        ("6. one slowly mixing mode", 0.999),
    ):
        results.append(
            check_one_mode(
                name,
                simulate(
                    numpy.random.default_rng(2),
                    numpy.zeros(5),
                    numpy.ones(5),
                    256,
                    correlation,
                ),
            )
        )
    results.append(check_slow_wide_mode(250))
    results.extend(check_slow_side())
    results.append(check_frozen_walker())
    results.append(check_two_gaps())
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
