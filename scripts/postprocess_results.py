"""
The post-processing file of one target (TEC-142).

One HDF5 file per target holds the post-processing's state and results: the
local chains (see local_chain.py), and the reference densities and draws of
each region's bridge, so that a rerun reuses them and more draws can be
added. The layout is in the TEC-142 comments on stage B and stage C
(2026-12-01).
"""

import h5py
import numpy

from bridge_sampling import ReferenceDensity

# The seed of each random generator is [seed, region, purpose, half, batch].
_purposes = {"split": 0, "fit": 1, "draws": 2}


class HalfDraws:
    """
    The reference density and the draws of one half of a region's bridge.

    See `bridge_sampling.bridge_half()` for how it is used.

    Attributes:
        num_batches(int):    How many batches of draws to have.
    """

    def __init__(self, fname, group_name, seed, num_batches):
        """
        Refer to one half's group of the post-processing file.

        Args:
            fname(str):    The post-processing file.

            group_name(str):    The half's HDF5 group in it.

            seed(list):    The start of the seed of every generator of this
                half: [seed, region].

            num_batches(int):    How many batches of draws to have.
        """

        self._fname = fname
        self._group_name = group_name
        self._seed = seed
        self._half = int(group_name.rsplit("half", 1)[1])
        self.num_batches = num_batches

    def get_rng(self, purpose, batch):
        """Return the generator for a purpose ("fit" or "draws") and batch."""

        return numpy.random.default_rng(
            [*self._seed, _purposes[purpose], self._half, batch]
        )

    def load_density(self, fingerprint):
        """Return the stored density if its fingerprint matches, else None."""

        with h5py.File(self._fname, "a") as output:
            group = output.get(self._group_name)
            if group is None or group.attrs.get("fingerprint") != fingerprint:
                return None
            return ReferenceDensity.from_arrays(
                {name: group["density"][name][()] for name in group["density"]}
            )

    def save_density(self, density, fingerprint):
        """Store a density, replacing anything stored for this half."""

        with h5py.File(self._fname, "a") as output:
            if self._group_name in output:
                del output[self._group_name]
            group = output.create_group(self._group_name)
            for name, values in density.get_arrays().items():
                group.create_dataset(f"density/{name}", data=values)
            # Last: a density without its fingerprint is never used.
            group.attrs["fingerprint"] = fingerprint

    def load_batches(self):
        """Return log q - log g at the draws of each stored batch, in order."""

        with h5py.File(self._fname, "r") as output:
            group = output[self._group_name]
            batches = []
            while f"batch{len(batches)}" in group:
                batches.append(group[f"batch{len(batches)}"][()])
            return batches

    def save_batch(self, log_ratios):
        """Store the next batch's log q - log g at its draws."""

        with h5py.File(self._fname, "a") as output:
            group = output[self._group_name]
            index = 0
            while f"batch{index}" in group:
                index += 1
            group.create_dataset(f"batch{index}", data=log_ratios)


class RegionDraws:
    """The reference densities and draws of both halves of a region's bridge."""

    def __init__(self, fname, region, seed, num_batches):
        """
        Refer to one region's draws in the post-processing file.

        Args:
            fname(str):    The post-processing file.

            region(int):    The region.

            seed(int):    The seed of post-processing (``config.seed``).

            num_batches(int):    How many batches of draws each half should
                have.
        """

        self._fname = fname
        self._region = int(region)
        self._seed = [seed, self._region]
        self._num_batches = num_batches

    def get_rng(self, purpose, batch):
        """Return the generator for splitting the walkers ("split", 0)."""

        return numpy.random.default_rng(
            [*self._seed, _purposes[purpose], 0, batch]
        )

    def half(self, index):
        """Return the store of one half (0 or 1)."""

        return HalfDraws(
            self._fname,
            f"regions/{self._region}/half{index}",
            self._seed,
            self._num_batches,
        )
