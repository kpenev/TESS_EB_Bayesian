"""
The segments of a samples file's chain, and archiving them (TEC-154).

A chain is sampled in segments: the current one is the ``mcmc`` group, and
each restart renames it ``prelim_mcmc_N``. When the likelihood changes, the
segments sampled with the old one are moved, keeping their names, into a new
group ``likelihood_<N>`` (one per change), so restarts no longer rank their
positions by stale log-probabilities, while the segments of each old
likelihood are kept together for the record (TEC-154 comment of 2026-12-03).
"""

from itertools import count

import h5py

from hacked_emcee_hdf5_backend import HDFBackend


def _get_prelim_names(samples_file):
    """Return the names of the ``prelim_mcmc_N`` groups, oldest first."""

    names = []
    while f"prelim_mcmc_{len(names)}" in samples_file:
        names.append(f"prelim_mcmc_{len(names)}")
    return names


def get_latest_last_step(samples_fname):
    """
    Return the last positions of the most recent segment that has steps.

    Args:
        samples_fname(str):    The samples file.

    Returns:
        array or None:    The walkers' positions at the last step, shape
        (walkers, parameters): of ``mcmc`` if it has steps, else of the
        latest ``prelim_mcmc_N`` that has; None if no segment has steps.
    """

    with h5py.File(samples_fname, "r") as samples_file:
        names = _get_prelim_names(samples_file)
        if "mcmc" in samples_file:
            names.append("mcmc")
        steps = {
            name: int(samples_file[name].attrs.get("iteration", 0))
            for name in names
        }
    for name in reversed(names):
        if steps[name] > 0:
            return (
                HDFBackend(samples_fname, name=name, read_only=True)
                .get_last_sample()
                .coords
            )
    return None


def archive_segments(samples_fname, include_current):
    """
    Move the chain's segments into a new ``likelihood_<N>`` group.

    Args:
        samples_fname(str):    The samples file.

        include_current(bool):    Whether to move the ``mcmc`` group too, not
            only the ``prelim_mcmc_N`` groups.

    Returns:
        (str, [str]):    The new group, and the segments moved into it.
    """

    with h5py.File(samples_fname, "r+") as samples_file:
        names = _get_prelim_names(samples_file)
        if include_current and "mcmc" in samples_file:
            names.append("mcmc")
        archive = next(
            f"likelihood_{index}"
            for index in count()
            if f"likelihood_{index}" not in samples_file
        )
        samples_file.create_group(archive)
        for name in names:
            samples_file.move(name, f"{archive}/{name}")
    return archive, names
