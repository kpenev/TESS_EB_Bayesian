"""
Test archiving chain segments after a likelihood change (TEC-154).

Builds small samples files with the real HDF5 backend (a current segment
with steps and two prelims; an empty current segment after a restart) and
checks `chain_segments` and `mcmc_sampling.restart_after_likelihood_change()`
against the TEC-154 comment of 2026-12-03, including the interplay with
TEC-140's mode-hop settings (a chain restarted after a likelihood change
takes the defaults).

Run with the pipeline's scripts on the path:

    PYTHONPATH=scripts python3 tests/chain_segments_test.py
"""

from os import path
from tempfile import mkdtemp
from types import SimpleNamespace

from emcee.state import State
import h5py
import numpy

from chain_segments import archive_segments, get_latest_last_step
from hacked_emcee_hdf5_backend import HDFBackend
from mcmc_sampling import restart_after_likelihood_change
from mode_hops import get_mode_hops

_num_walkers = 32
_num_parameters = 4


def _add_segment(fname, steps, offset, rename_to=None):
    """
    Sample a segment of random steps, optionally renaming it after.

    Returns:
        (HDFBackend, array or None):    The backend of ``mcmc`` and the
        segment's last positions (None without steps).
    """

    backend = HDFBackend(fname)
    backend.reset(_num_walkers, _num_parameters)
    last = None
    if steps:
        backend.grow(steps, None)
        rng = numpy.random.default_rng(int(offset * 10))
        for _ in range(steps):
            last = offset + rng.standard_normal((_num_walkers, _num_parameters))
            backend.save_step(
                State(last, log_prob=rng.standard_normal(_num_walkers)),
                numpy.ones(_num_walkers, dtype=bool),
            )
        backend.flush()
    if rename_to is not None:
        with h5py.File(fname, "r+") as samples_file:
            samples_file.move("mcmc", rename_to)
    return backend, last


def _layout(fname):
    """Return the file's groups, and those inside the likelihood archives."""

    with h5py.File(fname, "r") as samples_file:
        return {
            name: (
                sorted(samples_file[name])
                if name.startswith("likelihood_")
                else None
            )
            for name in samples_file
        }


def _check(label, run, expected):
    """Run a scenario and report whether its outcome is the expected one."""

    outcome = run()
    passed = outcome == expected
    print(f"{'PASS' if passed else 'FAIL'} {label}: {outcome}")
    return passed


def _three_segments(directory, name):
    """Return a file with two prelims and a current segment with steps."""

    fname = path.join(directory, f"{name}.h5")
    _add_segment(fname, 5, 1.0, "prelim_mcmc_0")
    _add_segment(fname, 5, 2.0, "prelim_mcmc_1")
    return (fname, *_add_segment(fname, 5, 3.0))


def _scenarios(directory):
    """Return the (label, run, expected) of every scenario."""

    def latest_is_current():
        fname, _, last = _three_segments(directory, "latest_current")
        return bool(numpy.array_equal(get_latest_last_step(fname), last))

    def latest_after_restart():
        fname = path.join(directory, "latest_prelim.h5")
        _add_segment(fname, 5, 1.0, "prelim_mcmc_0")
        last = _add_segment(fname, 5, 2.0, "prelim_mcmc_1")[1]
        _add_segment(fname, 0, 0.0)
        return bool(numpy.array_equal(get_latest_last_step(fname), last))

    def two_changes():
        fname = _three_segments(directory, "two_changes")[0]
        archive_segments(fname, include_current=True)
        _add_segment(fname, 5, 4.0, "prelim_mcmc_0")
        _add_segment(fname, 5, 5.0)
        archive_segments(fname, include_current=True)
        return _layout(fname)

    def restart_normal():
        fname, backend, last = _three_segments(directory, "restart")
        backend, initial_state, final_run = restart_after_likelihood_change(
            backend, SimpleNamespace(), None, True
        )
        mode_hops = get_mode_hops(
            fname, SimpleNamespace(mode_hop_move=None, mode_hop_fraction=None)
        )
        with h5py.File(fname, "r") as samples_file:
            saved = samples_file["mcmc/starting_positions"]
            # Every walker's starting position saved, for a resume after a
            # crash before the first step.
            saved = int(saved.attrs["num_positions_found"]) * bool(
                numpy.all(saved["defined"])
            )
        return (
            bool(numpy.array_equal(initial_state, last)),
            final_run,
            backend.iteration,
            saved,
            mode_hops,
            _layout(fname),
        )

    archived = ["mcmc", "prelim_mcmc_0", "prelim_mcmc_1"]
    return [
        ("latest step from the current segment", latest_is_current, True),
        (
            "latest step from the last prelim after a restart",
            latest_after_restart,
            True,
        ),
        (
            "two likelihood changes keep their segments apart",
            two_changes,
            {
                "likelihood_0": archived,
                "likelihood_1": ["mcmc", "prelim_mcmc_0"],
            },
        ),
        (
            "restart after a change: last step, archived, defaults",
            restart_normal,
            (
                True,
                True,
                0,
                _num_walkers,
                {"move": "family-mixture", "fraction": 0.1},
                {"likelihood_0": archived, "mcmc": None},
            ),
        ),
    ]


def main():
    """Run every scenario."""

    directory = mkdtemp()
    results = [
        _check(label, run, expected)
        for label, run, expected in _scenarios(directory)
    ]
    print(f"{sum(results)} of {len(results)} scenarios passed.")


if __name__ == "__main__":
    main()
