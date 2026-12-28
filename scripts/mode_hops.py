"""
The mode-hop settings of each chain segment (TEC-140).

The settings are attributes of a samples file's ``mcmc`` group
(``ModeHopMove``, ``ModeHopFraction``), so each segment keeps its own when
it is renamed ``prelim_mcmc_N`` at a restart. A restart is where they may
change deliberately (a change there does not bias the posterior); a default
change must not slip into a running chain (TEC-140 comment of 2026-12-03).
"""

from itertools import count

import h5py

# The mode-hop settings of a new chain.
default_mode_hops = {"move": "family-mixture", "fraction": 0.1}
# What a chain segment with steps but no recorded settings used (every chain
# of job group 9). Fixed, unlike the defaults, which may change.
_legacy_mode_hops = {"move": "family-mixture", "fraction": 0.1}


def _read_mode_hops(segment):
    """Return the mode-hop settings recorded on a chain segment, or None."""

    if "ModeHopMove" not in segment.attrs:
        return None
    move = segment.attrs["ModeHopMove"]
    return {
        "move": move.decode() if isinstance(move, bytes) else str(move),
        "fraction": float(segment.attrs["ModeHopFraction"]),
    }


def _get_previous_mode_hops(samples_file):
    """
    Return the mode-hop settings of the segment before a new one.

    That is the highest ``prelim_mcmc_N`` (renamed at the last restart); its
    recorded settings, or the legacy ones if it has none. Without one, the
    new segment starts a chain, which takes the defaults.
    """

    previous = None
    for prelim in count():
        if f"prelim_mcmc_{prelim}" not in samples_file:
            break
        previous = samples_file[f"prelim_mcmc_{prelim}"]
    if previous is None:
        return dict(default_mode_hops)
    return _read_mode_hops(previous) or dict(_legacy_mode_hops)


def read_mode_hops(samples_fname):
    """
    Return the mode-hop settings the current chain segment used.

    Unlike `get_mode_hops()`, the samples file is only read.

    Args:
        samples_fname(str):    The samples file, with a segment that has taken
            steps.

    Returns:
        dict:    The ``move`` and the ``fraction`` (the legacy ones if none
        are recorded).
    """

    with h5py.File(samples_fname, "r") as samples_file:
        return _read_mode_hops(samples_file["mcmc"]) or dict(_legacy_mode_hops)


def get_mode_hops(samples_fname, config):
    """
    Return and record the mode-hop settings of the current chain segment.

    A segment that has taken steps keeps its settings (the legacy ones if
    none are recorded), and an explicit ``--mode-hop-move`` or
    ``--mode-hop-fraction`` that differs is an error. A segment without
    steps takes the explicit values where given, and otherwise its recorded
    settings, or the previous segment's after a restart, or the defaults for
    a new chain.

    Args:
        samples_fname(str):    The samples file.

        config:    The command line configuration (``mode_hop_move`` and
            ``mode_hop_fraction``, None unless given).

    Returns:
        dict:    The ``move`` and the ``fraction``.
    """

    explicit = {
        name: value
        for name, value in (
            ("move", config.mode_hop_move),
            ("fraction", config.mode_hop_fraction),
        )
        if value is not None
    }
    with h5py.File(samples_fname, "r+") as samples_file:
        segment = samples_file["mcmc"]
        recorded = _read_mode_hops(segment)
        if segment.attrs["iteration"] > 0:
            settings = recorded or dict(_legacy_mode_hops)
            if any(settings[name] != value for name, value in explicit.items()):
                raise ValueError(
                    f"The chain in {samples_fname!r} uses mode hops {settings}"
                    f", but {explicit} was asked for: settings change only at "
                    "a restart."
                )
        else:
            settings = {
                **(recorded or _get_previous_mode_hops(samples_file)),
                **explicit,
            }
        segment.attrs["ModeHopMove"] = settings["move"]
        segment.attrs["ModeHopFraction"] = settings["fraction"]
    return settings
