"""
Test the recording of mode-hop settings per chain segment (TEC-140).

Builds small samples files with the real HDF5 backend in the layouts that
occur (a legacy segment with steps and no recorded settings, a new chain,
restarts after a recorded and after a legacy segment) and checks
`mode_hops.get_mode_hops()` against the rules of the TEC-140 comment of
2026-12-03. A last case builds the moves with `mcmc_sampling.get_moves()`
on a file carrying a real family-proposals group.

Run with the pipeline's scripts on the path:

    PYTHONPATH=scripts python3 tests/mode_hops_test.py [--proposals-from F]
"""

from argparse import ArgumentParser
from os import path
from tempfile import mkdtemp
from types import SimpleNamespace

import h5py

from hacked_emcee_hdf5_backend import HDFBackend
from mcmc_sampling import get_moves
from mode_hops import get_mode_hops, read_mode_hops

_num_walkers = 8
_num_parameters = 21


def _config(move=None, fraction=None):
    """Return a configuration with the given explicit mode-hop options."""

    return SimpleNamespace(mode_hop_move=move, mode_hop_fraction=fraction)


def _new_segment(fname, steps=0, settings=None):
    """Start a fresh ``mcmc`` group, with a number of steps and settings."""

    HDFBackend(fname).reset(_num_walkers, _num_parameters)
    with h5py.File(fname, "r+") as samples_file:
        samples_file["mcmc"].attrs["iteration"] = steps
        if settings is not None:
            samples_file["mcmc"].attrs["ModeHopMove"] = settings["move"]
            samples_file["mcmc"].attrs["ModeHopFraction"] = settings["fraction"]


def _restart(fname):
    """Rename ``mcmc`` to the next ``prelim_mcmc_N``, as a restart does."""

    with h5py.File(fname, "r+") as samples_file:
        prelim = 0
        while f"prelim_mcmc_{prelim}" in samples_file:
            prelim += 1
        samples_file.move("mcmc", f"prelim_mcmc_{prelim}")
    _new_segment(fname)


def _recorded(fname, group="mcmc"):
    """Return the settings recorded on a group."""

    with h5py.File(fname, "r") as samples_file:
        attributes = samples_file[group].attrs
        return {
            "move": str(attributes["ModeHopMove"]),
            "fraction": float(attributes["ModeHopFraction"]),
        }


def _check(label, run, expected):
    """Run a scenario and report whether its outcome is the expected one."""

    try:
        outcome = run()
    except ValueError as error:
        outcome = f"error: {error}"
    passed = (
        outcome.startswith("error")
        if expected == "error"
        else outcome == expected
    )
    print(f"{'PASS' if passed else 'FAIL'} {label}: {outcome}")
    return passed


def _scenarios(directory):
    """Return the (label, run, expected) of every scenario."""

    legacy = {"move": "family-mixture", "fraction": 0.1}

    def fresh(name, **segment):
        fname = path.join(directory, f"{name}.h5")
        _new_segment(fname, **segment)
        return fname

    def legacy_resume():
        fname = fresh("legacy", steps=5)
        get_mode_hops(fname, _config())
        return _recorded(fname)

    def legacy_explicit_same():
        return get_mode_hops(
            fresh("legacy_same", steps=5), _config(fraction=0.1)
        )

    def restart_inherits():
        fname = fresh(
            "restart",
            steps=5,
            settings={"move": "differential-evolution", "fraction": 0.2},
        )
        _restart(fname)
        get_mode_hops(fname, _config())
        return _recorded(fname)

    def restart_explicit():
        fname = fresh("restart_explicit", steps=5, settings=legacy)
        _restart(fname)
        get_mode_hops(fname, _config(fraction=0.3))
        return (_recorded(fname), _recorded(fname, "prelim_mcmc_0"))

    def restart_after_legacy():
        fname = fresh("restart_legacy", steps=5)
        _restart(fname)
        get_mode_hops(fname, _config())
        return _recorded(fname)

    return [
        (
            "legacy segment resumed: legacy values recorded",
            legacy_resume,
            legacy,
        ),
        (
            "legacy segment resumed with a different explicit fraction",
            lambda: get_mode_hops(
                fresh("legacy_conflict", steps=5), _config(fraction=0.2)
            ),
            "error",
        ),
        (
            "legacy segment resumed with the same explicit fraction",
            legacy_explicit_same,
            legacy,
        ),
        (
            "new chain: defaults",
            lambda: get_mode_hops(fresh("new"), _config()),
            {"move": "family-mixture", "fraction": 0.1},
        ),
        (
            "new chain with an explicit move",
            lambda: get_mode_hops(
                fresh("new_explicit"), _config(move="differential-evolution")
            ),
            {"move": "differential-evolution", "fraction": 0.1},
        ),
        (
            "restart without explicit options: previous segment's settings",
            restart_inherits,
            {"move": "differential-evolution", "fraction": 0.2},
        ),
        (
            "restart with an explicit fraction: new segment changes, old keeps",
            restart_explicit,
            ({"move": "family-mixture", "fraction": 0.3}, legacy),
        ),
        (
            "restart after a legacy segment: legacy values",
            restart_after_legacy,
            legacy,
        ),
    ]


def _check_moves(directory, proposals_from):
    """Build the moves on a file with real family proposals."""

    fname = path.join(directory, "moves.h5")
    _new_segment(fname, steps=5)
    with h5py.File(proposals_from, "r") as source, h5py.File(
        fname, "r+"
    ) as target:
        source.copy("family_proposals", target)
    moves = get_moves(read_mode_hops(fname), fname)
    outcome = [
        (type(move).__name__, round(weight, 3)) for move, weight in moves
    ]
    return _check(
        "moves of a legacy segment with real family proposals",
        lambda: outcome,
        [("StretchMove", 0.9), ("MHMove", 0.1)],
    )


def main():
    """Run every scenario."""

    parser = ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument(
        "--proposals-from",
        default="/mnt/md2/TESS_EBs/gen2/debug/juno_final/"
        "tess204497617_samples.h5",
        help="A samples file whose family proposals the last case copies.",
    )
    options = parser.parse_args()
    directory = mkdtemp()
    results = [
        _check(label, run, expected)
        for label, run, expected in _scenarios(directory)
    ]
    if path.exists(options.proposals_from):
        results.append(_check_moves(directory, options.proposals_from))
    print(f"{sum(results)} of {len(results)} scenarios passed.")


if __name__ == "__main__":
    main()
