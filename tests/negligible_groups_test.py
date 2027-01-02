"""
Test steps 3 to 6 of the TEC-164 design on a toy posterior.

The posterior is a mixture of 21-D Gaussians of unit width, far apart, so the
weight of each is known. The main chain's walkers never leave the mode they
are in. One mode holds most walkers, another a dozen. A third holds one
stuck walker, and a fourth two that never moved, both with negligible weights.
The last holds two walkers that rarely moved, near a peak that matters, and
that together cover only a few of the 21 directions.

Post-processing must drop exactly the two negligible modes, start a local
chain from the few positions of the last one, and find the weights of the
other three. A rerun must repeat neither the choice nor the local chains, a
file for other regions must be started afresh, and a bridge without enough
useful draws must end in a review.

Run with the pipeline's scripts on the path (about 3 minutes):

    PYTHONPATH=scripts python3 tests/negligible_groups_test.py
"""

import logging
from os import path
import sys
from tempfile import mkdtemp

from emcee.moves import StretchMove
import h5py
import numpy
from scipy.special import logsumexp

from hacked_emcee_hdf5_backend import HDFBackend
from local_chain import get_starting_walkers
from main_chain import MainChain
from negligible_groups import choose_negligible
from postprocess import main as postprocess, parse_command_line

_tic_id = 1
_num_parameters = 21
_num_steps = 2000
_separation = 40.0
# The log of each mode's weight relative to the first, and its walkers.
_log_weights = numpy.array([0.0, -2.0, -25.0, -12.0, -3.0])
_num_walkers = (113, 12, 1, 2, 2)
_negligible = (2, 3)
_centers = _separation * numpy.eye(len(_log_weights), _num_parameters)


class _ToyLogProbability:
    """The toy posterior, called as `LogLikelihood` is."""

    isochrone_interpolation = "toy"

    def __call__(self, position):
        """Return the log-probability and the blobs of a position."""

        log_prob = logsumexp(
            _log_weights - 0.5 * numpy.sum((position - _centers) ** 2, axis=1),
        ) - 0.5 * _num_parameters * numpy.log(2.0 * numpy.pi)
        return (log_prob, *position)


def _simulate(rng):
    """Return the main chain's positions, shape (steps, walkers, 21)."""

    correlation = 0.9
    parts = []
    for mode, num_walkers in enumerate(_num_walkers):
        shape = (_num_steps, num_walkers, _num_parameters)
        offsets = numpy.empty(shape)
        offsets[0] = rng.standard_normal(shape[1:])
        for step in range(1, _num_steps):
            offsets[step] = correlation * offsets[step - 1] + numpy.sqrt(
                1 - correlation**2
            ) * rng.standard_normal(shape[1:])
        if mode == 3:
            offsets[:] = offsets[0]
        if mode == 4:
            # Near the peak, each at one of three positions.
            offsets = 0.2 * offsets[numpy.arange(_num_steps) * 3 // _num_steps]
        parts.append(_centers[mode] + offsets)
    return numpy.concatenate(parts, axis=1)


class _ToyMainChain(MainChain):
    """The main chain of the toy posterior."""

    log_probability = _ToyLogProbability()

    def get_moves(self):
        """Return emcee's default move."""

        return [(StretchMove(), 1.0)]


def _write_samples(fname, positions):
    """Write the main chain to a samples file."""

    evaluated = numpy.array(
        [
            _ToyLogProbability()(position)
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


def _get_config(directory, *options):
    """Return post-processing's configuration for the toy."""

    return parse_command_line(
        [
            str(_tic_id),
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
            *options,
        ]
    )


def _get_modes(rule, positions):
    """Return the mode each region's positions are in."""

    nearest = numpy.argmax(positions[..., : len(_centers)], axis=-1)
    modes = {}
    for region in numpy.unique(rule.labels):
        (mode,) = numpy.unique(nearest[rule.labels == region])
        modes[int(region)] = int(mode)
    return modes


def _check_weights(rule, masses, modes):
    """Check the regions dropped and the weights of the others."""

    dropped = sorted({modes[region] for region in rule.dropped_regions})
    kept = [mode for mode in range(len(_log_weights)) if mode not in dropped]
    expected = numpy.exp(_log_weights - logsumexp(_log_weights[kept]))
    pulls = {}
    for mode in kept:
        # Walkers that rarely moved are cut apart: several regions per mode.
        parts = [
            mass for region, mass in masses.items() if modes[region] == mode
        ]
        weight = sum(mass.weight for mass in parts)
        error = numpy.sqrt(
            sum(
                (mass.weight * mass.log_weight_error_upper) ** 2
                for mass in parts
            )
        )
        pulls[mode] = (
            float(weight),
            float(expected[mode]),
            float((weight - expected[mode]) / error),
        )
    return [
        _report(
            "only the negligible modes are dropped",
            dropped == list(_negligible),
            f"modes {dropped}, their limits' sum {rule.dropped_limit:.2g}",
        ),
        _report(
            "weights within 4 errors",
            all(abs(pull[2]) < 4 for pull in pulls.values()),
            f"mode: (weight, expected, pull): {pulls}",
        ),
    ]


def _check_file(config, first):
    """Check what is stored, and that a rerun repeats nothing."""

    fname = config.postprocess_fname_pattern.format(tic_id=_tic_id)

    def read():
        """Return the root's attributes, choice and local-chain lengths."""

        with h5py.File(fname, "r") as output:
            return (
                dict(output.attrs),
                dict(output["negligible_groups"].attrs),
                {
                    name: int(chain.attrs["iteration"])
                    for name, chain in output["local_chains"].items()
                },
            )

    attributes, choice, chains = read()
    main_chain = _ToyMainChain(config)
    postprocess(config, main_chain)
    repeated = read()
    results = [
        _report(
            "dropped regions stored",
            attributes["dropped_regions"].tolist() == first.dropped_regions
            and attributes["dropped_weight_limit"] == first.dropped_limit,
            f"{attributes['dropped_regions']}, "
            f"{attributes['dropped_weight_limit']:.2g}",
        ),
        _report(
            "a rerun keeps the choice and the local chains",
            repeated[1]["log_reference"] == choice["log_reference"]
            and all(
                steps >= chains[name] for name, steps in repeated[2].items()
            )
            and set(chains) == set(repeated[2]),
            f"{chains} -> {repeated[2]}",
        ),
    ]
    with h5py.File(fname, "a") as output:
        output.attrs["region_fingerprint"] = "other regions"
        output.attrs["marker"] = True
    rule = postprocess(
        _get_config(
            path.dirname(fname),
            "--bridge-min-useful-draws=1e9",
            "--local-chain-block=500",
            "--local-chain-run-steps=500",
        ),
        main_chain,
    )[0]
    attributes = read()[0]
    results += [
        _report(
            "a file for other regions is started afresh",
            "marker" not in attributes,
            f"stop reason {attributes['stop_reason']!r}",
        ),
        _report(
            "failed bridges: nothing dropped, review",
            not rule.dropped_regions
            and attributes["stop_reason"].startswith("review: bridge failed")
            and not attributes["converged"],
            f"dropped {rule.dropped_regions}",
        ),
    ]
    return results


def _check_choice():
    """Check which groups are chosen for given limits."""

    limits = {1: -5.0, 2: -5.5, 3: -1.0, 4: -30.0}
    chosen, total = choose_negligible(limits, 0.0, 0.01)
    # e^-5.5 + e^-5 = 0.0108 is too much, e^-5.5 = 0.0041 is not.
    return _report(
        "groups are dropped by the sum of their limits",
        chosen == [4, 2] and abs(total - numpy.exp(-5.5)) < 1e-9,
        f"{chosen}, {total:.4f}",
    )


def _check_starts():
    """Check starting walkers near an edge of the region."""

    rng = numpy.random.default_rng(1)
    positions = numpy.zeros((3, _num_parameters))
    positions[:, 0] = (0.0, 0.5, 1.0)
    # The positions are this far inside the edge.
    margin = 1e-5
    walkers = get_starting_walkers(
        {
            "positions": positions,
            "owners": numpy.zeros(3, dtype=int),
            "widths": numpy.ones(_num_parameters),
        },
        64,
        rng,
        lambda points: numpy.where(points[:, 1] < margin, 0.0, -numpy.inf),
    )
    spreads = walkers.std(axis=0)
    return _report(
        "walkers start in the region, spread in all directions",
        (walkers[:, 1] < margin).all()
        and numpy.linalg.matrix_rank(walkers - walkers.mean(axis=0))
        == _num_parameters
        and (numpy.abs(spreads[2:] - 1e-3) < 1e-3).all(),
        f"spreads {spreads.min():.2g} to {spreads.max():.2g}",
    )


def main():
    """Run the checks; exit with 1 if any fails."""

    results = [_check_choice(), _check_starts()]
    directory = mkdtemp()
    config = _get_config(directory)
    positions = _simulate(numpy.random.default_rng(0))
    _write_samples(
        config.samples_fname_pattern.format(tic_id=_tic_id), positions
    )
    main_chain = _ToyMainChain(config)
    rule, masses, _ = postprocess(config, main_chain)
    results += _check_weights(rule, masses, _get_modes(rule, positions))
    results += _check_file(config, rule)
    print(f"{sum(results)} of {len(results)} checks passed.")
    sys.exit(not all(results))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
