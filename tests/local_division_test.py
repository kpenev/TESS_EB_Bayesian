"""
Test that local chains divide small groups the main chain cannot (TEC-164).

The posterior is a mixture of 21-D Gaussians of unit width with known weights:
a main mode with most walkers, and two smaller ones, 12 apart, in which the
walkers of the main chain hardly move. Ten are in the first of these and one
in the second. They start as a single small group, as if the splitting could
not tell them apart. The second mode is tried with a negligible weight and
with one that matters, and once it is empty, with all eleven walkers in the
first: then nothing may be divided.

Post-processing must divide the group if the second mode matters, keep it whole
if there is none, and always find the right weights. A negligible mode must
either be divided off and dropped, or hold at most 1% of the local chain's
samples after its discard: local walkers leave it for the far more probable
one, but the last may do so late. A rerun must continue with the same regions
and local chains. The local chains of the parts must start in their own mode.

Run with the pipeline's scripts on the path:

    PYTHONPATH=scripts python3 tests/local_division_test.py CASE

with CASE one of negligible, matters and single (all if omitted).
"""

import logging
from os import path
import sys
from tempfile import mkdtemp

from emcee.moves import StretchMove
import h5py
import numpy
from scipy.special import logsumexp

from corner_plot import plot_main_chain
from hacked_emcee_hdf5_backend import HDFBackend
from local_chain import get_backend, get_group_input, starts_group
from main_chain import MainChain
from postprocess import parse_command_line, process_regions, save_results
from parameter_summary import get_parameter_summary
from postprocess_results import read_results, write_parameters
from slow_directions import count_correlation_times
from walker_groups import find_groups

_num_parameters = 21
_num_steps = 2000
_num_large = 117
_centers = numpy.zeros((3, _num_parameters))
_centers[1:, 0] = 40.0
_centers[2, 1] = 12.0
# The log weights of the modes, and the walkers in the two small ones.
_cases = {
    "negligible": ((0.0, -2.0, -22.0), (10, 1)),
    "matters": ((0.0, -2.0, -2.5), (10, 1)),
    "single": ((0.0, -2.0, -numpy.inf), (11, 0)),
}


class _ToyLogProbability:
    """The toy posterior, called as `LogLikelihood` is."""

    isochrone_interpolation = "toy"

    def __init__(self, log_weights):
        """Set the log weights of the modes."""

        self._log_weights = numpy.array(log_weights)

    def __call__(self, position):
        """Return the log-probability and the blobs of a position."""

        log_prob = logsumexp(
            self._log_weights
            - 0.5 * numpy.sum((position - _centers) ** 2, axis=1),
        ) - 0.5 * _num_parameters * numpy.log(2.0 * numpy.pi)
        return (log_prob, *position)


class _ToyMainChain(MainChain):
    """The main chain of the toy posterior."""

    log_probability = None

    def __init__(self, config, log_probability):
        """Read the main chain sampled from the given posterior."""

        super().__init__(config)
        self.log_probability = log_probability

    def get_moves(self):
        """Return emcee's default move."""

        return [(StretchMove(), 1.0)]


def _simulate(walkers, rng):
    """Return the main chain, shape (steps, walkers, 21), and the modes."""

    modes = numpy.repeat([0, 1, 2], (_num_large, *walkers))
    # Correlation times across the chain: 200 in the main mode, 0.5 in the
    # others.
    correlation = numpy.exp(-numpy.where(modes == 0, 200.0, 0.5) / _num_steps)[
        :, None
    ]
    offsets = rng.standard_normal((_num_steps, modes.size, _num_parameters))
    for step in range(1, _num_steps):
        offsets[step] = (
            correlation * offsets[step - 1]
            + numpy.sqrt(1 - correlation**2) * offsets[step]
        )
    return _centers[modes] + offsets, modes


def _write_samples(fname, positions, log_probability):
    """Write the main chain to a samples file."""

    evaluated = numpy.array(
        [
            log_probability(position)
            for position in positions.reshape(-1, _num_parameters)
        ]
    ).reshape(*positions.shape[:2], -1)
    HDFBackend(fname).reset(positions.shape[1], _num_parameters)
    with h5py.File(fname, "a") as samples_file:
        chain = samples_file["mcmc"]
        for name, data in (
            ("chain", positions),
            ("log_prob", evaluated[..., 0]),
            ("blobs", evaluated[..., 1:]),
        ):
            if name in chain:
                del chain[name]
            chain.create_dataset(name, data=data)
        chain.attrs["iteration"] = len(positions)
        chain.attrs["has_blobs"] = True


def _report(name, passed, detail):
    """Print one check's outcome and return whether it passed."""

    print(f"{'PASS' if passed else 'FAIL'}: {name}: {detail}", flush=True)
    return passed


def _group(positions, modes, config):
    """Return the grouping with the two small modes in a single group."""

    in_small = numpy.broadcast_to(modes > 0, positions.shape[:2])
    num_times = count_correlation_times(positions, in_small)
    print(f"The small group covers {num_times:.1f} correlation times.")
    grouping = find_groups(positions, config)
    labels = grouping[0].copy()
    labels[in_small] = labels[:, modes == 1][0, 0]
    assert len(numpy.unique(labels)) == 2
    return (labels, *grouping[1:])


def _count_local_samples(main_chain, labels, region, mode, config):
    """Return how many samples a region's local chain has in a mode, of all."""

    group_input = get_group_input(labels, region, main_chain, config)
    with h5py.File(group_input["fname"], "r") as results:
        discard = int(results[group_input["chain_name"]].attrs["discard"])
    samples = get_backend(group_input, read_only=True).get_chain(
        discard=discard, flat=True
    )
    distances = [
        numpy.sum((samples - center) ** 2, axis=1) for center in _centers
    ]
    return int((numpy.argmin(distances, axis=0) == mode).sum()), len(samples)


def _check_regions(case, region_modes, dropped, count_local):
    """
    Check that the regions are the right ones.

    Args:
        case(str):    The case.

        region_modes(dict):    The modes of the walkers in each region.

        dropped(list):    The regions dropped as negligible.

        count_local(callable):    Returns how many samples the local chain of
            a region has in the second small mode, and how many in all.

    Returns:
        bool:    Whether they are.
    """

    divided = all(len(modes) == 1 for modes in region_modes.values())
    dropped_modes = [region_modes[region] for region in dropped]
    detail = f"modes by region {region_modes}, dropped {dropped}"
    if case != "negligible":
        return _report(
            f"{case}: one region per mode, none dropped",
            divided and not dropped,
            detail,
        )
    if divided:
        return _report(
            f"{case}: divided off and dropped", dropped_modes == [[2]], detail
        )
    (together,) = [
        region for region, modes in region_modes.items() if len(modes) > 1
    ]
    count, total = count_local(together)
    return _report(
        f"{case}: not divided, at most 1% of local samples in the negligible mode",
        region_modes[together] == [1, 2]
        and not dropped
        and total > 0
        and count <= 0.01 * total,
        f"{detail}, {count} of {total} samples there",
    )


def _get_config():
    """Return the configuration, with all files in a new directory."""

    directory = mkdtemp()
    return parse_command_line(
        [
            "1",
            "--burn-in=0",
            "--thin=1",
            "--local-chains",
            "--num-parallel=8",
            # Each mode is a Gaussian.
            "--bridge-max-components=2",
            "--bridge-mixture-inits=1",
            # At about 4 correlation times, the bridge's log evidence is 0.02
            # too low: its halves share the ensemble's fluctuations.
            "--local-chain-block=4000",
            "--local-chain-run-steps=4000",
            # Whatever the main chain's errors.
            "--local-chain-min-main-steps=0",
            f"--samples-fname-pattern={directory}/{{tic_id}}_samples.h5",
            f"--postprocess-fname-pattern={directory}/{{tic_id}}_post.h5",
            f"--corner-plot-fname={directory}/corner.png",
            # The parameters that separate the modes.
            "--chain-expression=mtotal=mtotal",
            "--chain-expression=mratio=mratio",
        ]
    )


def _get_region_modes(labels, modes):
    """Return the modes of the walkers ever in each region."""

    return {
        int(region): numpy.unique(
            modes[(labels == region).any(axis=0)]
        ).tolist()
        for region in numpy.unique(labels)
    }


def _check_starts(case, region_modes, config):
    """Check that the parts' chains start from the divided chain's last steps."""

    with h5py.File(
        config.postprocess_fname_pattern.format(tic_id=1), "r"
    ) as results:
        starts = {
            int(region): positions[()]
            for region, positions in results.get(starts_group, {}).items()
        }
    modes = {
        region: numpy.unique(
            [
                numpy.argmin(numpy.sum((_centers - position) ** 2, axis=1))
                for position in positions
            ]
        ).tolist()
        for region, positions in starts.items()
    }
    return _report(
        f"{case}: 64 starting positions in each part's own mode",
        modes == {region: region_modes[region] for region in (1, 2)}
        and all(len(positions) == 64 for positions in starts.values()),
        f"modes by region {modes}",
    )


def _check_plot(case, main_chain, processed, config):
    """Check that the review's corner plot can be made from the results."""

    grouping, rule, _, results = processed
    fname = config.postprocess_fname_pattern.format(tic_id=1)
    save_results(main_chain, grouping[:4], rule, results, config)
    write_parameters(
        fname,
        get_parameter_summary(
            main_chain, (rule.labels, rule), results[:2], config
        ),
        config.convergence_quantiles,
    )
    plot_main_chain(
        main_chain,
        rule.labels,
        set(rule.dropped_regions),
        config,
        read_results(fname),
    )
    numbers = numpy.unique(rule.labels).tolist()
    return _report(
        f"{case}: no gaps in the region numbers, and a corner plot",
        numbers == list(range(len(numbers)))
        and path.exists(config.corner_plot_fname),
        f"regions {numbers}, {config.corner_plot_fname}",
    )


def _run_case(case):
    """Run one case and return the outcome of its checks."""

    log_weights, walkers = _cases[case]
    config = _get_config()
    log_probability = _ToyLogProbability(log_weights)
    positions, modes = _simulate(walkers, numpy.random.default_rng(0))
    _write_samples(
        config.samples_fname_pattern.format(tic_id=1),
        positions,
        log_probability,
    )
    main_chain = _ToyMainChain(config, log_probability)
    grouping = _group(positions, modes, config)
    processed = process_regions(main_chain, grouping, config)
    rule, _, (target, _, reason) = processed[1:]
    region_modes = _get_region_modes(rule.labels, modes)
    print(f"{case}: {reason}")
    results = [
        _check_regions(
            case,
            region_modes,
            list(rule.dropped_regions),
            lambda region: _count_local_samples(
                main_chain, rule.labels, region, 2, config
            ),
        )
    ]
    if case == "matters":
        results.append(_check_starts(case, region_modes, config))
    kept = [
        mode
        for mode in numpy.unique(modes)
        if case != "negligible" or mode != 2
    ]
    expected = numpy.exp(
        numpy.array(log_weights) - logsumexp(numpy.array(log_weights)[kept])
    )
    pulls = {
        region_modes[region][0]: (
            float(mass.weight),
            float(expected[region_modes[region][0]]),
            float(
                numpy.log(mass.weight / expected[region_modes[region][0]])
                / mass.log_weight_error_upper
            ),
        )
        for region, mass in target.masses.items()
    }
    results.append(
        _report(
            f"{case}: weights within 4 errors",
            all(abs(pull[2]) < 4 for pull in pulls.values()),
            f"mode: (weight, expected, pull): {pulls}",
        )
    )
    results.append(_check_plot(case, main_chain, processed, config))
    repeated = process_regions(main_chain, grouping, config)
    results.append(
        _report(
            f"{case}: a rerun keeps the regions and weights",
            numpy.array_equal(repeated[1].labels, rule.labels)
            and all(
                abs(mass.weight - target.masses[region].weight)
                < 4 * mass.weight * mass.log_weight_error_upper
                for region, mass in repeated[3][0].masses.items()
            ),
            f"regions {sorted(repeated[3][0].masses)}",
        )
    )
    return results


def main():
    """Run the cases; exit with 1 if any check fails."""

    # Parsing the options of post-processing must not see the case.
    cases = sys.argv[1:] or list(_cases)
    results = [outcome for case in cases for outcome in _run_case(case)]
    print(f"{sum(results)} of {len(results)} checks passed.")
    sys.exit(not all(results))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
