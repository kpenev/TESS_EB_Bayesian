"""
The post-processing file of one target (TEC-142).

One HDF5 file per target holds the post-processing's state and results: the
local chains (see local_chain.py), and the reference densities and draws of
each region's bridge, so that a rerun reuses them and more draws can be
added. The layout is in the TEC-142 comments on stage B and stage C
(2026-12-01).
"""

from os import path

import git
import h5py
import numpy

from bridge_sampling import ReferenceDensity

# The seed of each random generator is [seed, region, purpose, half, batch].
_purposes = {"split": 0, "fit": 1, "draws": 2}

# From this commit on, a small region's extra discard (``quantile_parts``) is
# stored in its local chain's steps; before it, it was multiplied by the main
# chain's thinning, though local chains are not thinned.
_extra_discard_fix = "798b1491559d98257167f388cfbe29ac1186c2bf"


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


# The columns of a group's convergence table: per quantile of each quantity,
# its value, error and whether it converged, with the steps of the mixing test
# behind it (all in chain steps): those discarded at the start of the window,
# the Raftery-Lewis burn-in estimate after them (infinite if walkers do not
# move both ways) and the mean steps in the group of the walkers ever in it
# after the discard. A quantile mixes if burn_in <= min(discard, steps).
_convergence_dtype = numpy.dtype(
    [
        ("quantity", "S32"),
        ("level", float),
        ("value", float),
        ("error", float),
        ("converged", bool),
        ("discard", numpy.int64),
        ("burn_in", float),
        ("steps", float),
    ]
)

# The columns of each region's part of each quantile's error budget (see
# `error_budget.QuantileBudget`): its contribution to sigma_F^2 with the lower
# bound of its log evidence's error (the verdict), the parts of its
# contribution with the upper bound (reduced by more draws, by more
# local-chain steps, only by more main-chain sampling), F_r(x_q), sigma_r,
# whether the region's indicator mixes, and the chain steps discarded for
# this quantile beyond the region's discard.
_quantile_parts_dtype = numpy.dtype(
    [
        ("quantity", "S32"),
        ("level", float),
        ("region", numpy.int16),
        ("lower", float),
        ("draw", float),
        ("local", float),
        ("fixed", float),
        ("share", float),
        ("sigma", float),
        ("mixed", bool),
        ("extra_discard", numpy.int64),
    ]
)

# The columns of the combined posterior's error budget (stage C).
_quantiles_dtype = numpy.dtype(
    [
        ("quantity", "S32"),
        ("level", float),
        ("value", float),
        ("error", float),
        ("error_upper", float),
        ("error_unlimited", float),
        ("converged", bool),
    ]
)


def get_error_parts(estimate):
    """
    Return the parts of a cross-fitted log evidence's error, by source.

    Args:
        estimate(CrossFitEstimate):    See
            `bridge_sampling.cross_fit_log_evidence()`.

    Returns:
        dict:    ``error_draws``, the error from the draws (independent between
        the halves), and ``error_samples_lower`` and ``error_samples_upper``,
        the error from the chain's samples if the halves' sample terms are
        independent or fully correlated.
    """

    draws = [half.draw_variance for half, _ in estimate.halves]
    samples = [half.sample_variance for half, _ in estimate.halves]
    return {
        "error_draws": numpy.sqrt(sum(draws)) / 2,
        "error_samples_lower": numpy.sqrt(sum(samples)) / 2,
        "error_samples_upper": sum(numpy.sqrt(samples)) / 2,
    }


def get_log_z_errors(estimate):
    """
    Return the error of a region's log evidence by bound and by part.

    Args:
        estimate(CrossFitEstimate or None):    The region's bridge estimate,
            None for a target with a single region (weight 1, no error).

    Returns:
        dict:    ``lower``, ``upper``, ``draws``, ``samples_lower`` and
        ``samples_upper`` (see `get_error_parts()`).
    """

    if estimate is None:
        return dict.fromkeys(
            ["lower", "upper", "draws", "samples_lower", "samples_upper"], 0.0
        )
    errors = {
        name[len("error_") :]: value
        for name, value in get_error_parts(estimate).items()
    }
    errors.update(lower=estimate.error_lower, upper=estimate.error_upper)
    return errors


def write_results(fname, provenance, labels, regions, budget):
    """
    Write a target's post-processing results (TEC-142 stages B and C).

    The file is updated in place: its local chains and stored draws are kept,
    and so are the groups of regions from earlier runs, though only the
    regions listed in the root's ``regions`` attribute are current.

    Args:
        fname(str):    The post-processing file.

        provenance(dict):    The root's attributes: ``tic_id``,
            ``chain_file``, ``chain_steps`` (the chain's length when
            post-processed), ``burn_in``, ``thin``, ``seed``, ``git_hash``,
            ``converged``, ``stop_reason`` (why the automatic extensions
            stopped: "converged", or what the review is for),
            ``dropped_regions`` and ``dropped_weight_limit`` (the small
            regions that cannot matter and the sum of their upper limits, see
            `negligible_groups.drop_negligible()`), ``unweighed_regions`` (the
            small regions whose local chains wait for more main-chain
            sampling, see `extensions.weigh_large_regions()`).

        labels(array):    The region of each main-chain position after the
            burn-in (thinned), shape (steps, walkers); positions in no region
            (dropped or unweighed small groups) are labelled by their group
            anyway, and are not in ``regions``.

        regions(dict):    For each region, its attributes (``weight``,
            ``log_evidence``, the errors, ``chain_fraction``, ``large``,
            ``draw_batches`` per half of its bridge, ``useful_draws`` and
            ``num_components`` of each half, and ``discard``, or
            ``local_chain`` with ``local_chain_steps``,
            ``local_chain_verdict`` and ``pessimistic_weight``, NaN unless
            the chain is unresolved; ``found_by``: how the grouping found
            it) and, for large regions, ``convergence``: a row per quantile
            with the columns of ``_convergence_dtype``.

        budget([QuantileBudget]):    The error budget of each quantile of the
            combined posterior (see `error_budget.get_budget()`), written as
            the table ``quantiles``, with each region's part in the table
            ``quantile_parts`` (columns of ``_quantile_parts_dtype``).
    """

    with h5py.File(fname, "a") as output:
        output.attrs.update(provenance)
        output.attrs["regions"] = sorted(int(region) for region in regions)
        for name, data in (
            ("labels", labels.astype(numpy.int16)),
            (
                "quantiles",
                numpy.array(
                    [
                        (
                            row.quantity.encode(),
                            row.level,
                            row.value,
                            row.error,
                            row.error_upper,
                            row.error_unlimited,
                            row.converged,
                        )
                        for row in budget
                    ],
                    dtype=_quantiles_dtype,
                ),
            ),
            (
                "quantile_parts",
                numpy.array(
                    [
                        (
                            row.quantity.encode(),
                            row.level,
                            region,
                            row.lower_variances[region],
                            *row.variances[region],
                            *row.chain_errors[region][:3],
                            # In chain steps, as the region's discard: a large
                            # region's are thinned, a local chain's are not.
                            row.chain_errors[region][3]
                            * (
                                provenance["thin"]
                                if regions[region]["large"]
                                else 1
                            ),
                        )
                        for row in budget
                        for region in sorted(row.variances)
                    ],
                    dtype=_quantile_parts_dtype,
                ),
            ),
        ):
            if name in output:
                del output[name]
            output.create_dataset(name, data=data)
        for region, attributes in regions.items():
            group = output.require_group(f"regions/{int(region)}")
            for name in list(group.attrs):
                del group.attrs[name]
            convergence = attributes.get("convergence")
            group.attrs.update(
                {
                    name: value
                    for name, value in attributes.items()
                    if name != "convergence" and value is not None
                }
            )
            if "convergence" in group:
                del group["convergence"]
            if convergence is not None:
                group.create_dataset(
                    "convergence",
                    data=numpy.array(
                        [
                            (quantity.encode(), *rest)
                            for quantity, *rest in convergence
                        ],
                        dtype=_convergence_dtype,
                    ),
                )


def write_parameters(fname, parameters, levels):
    """
    Write the parameter table to the post-processing file.

    Args:
        fname(str):    The post-processing file (after `write_results()`).

        parameters(dict):    For each parameter, its value in the best sample
            and its quantile of the combined posterior at each level (see
            `postprocess.get_parameter_summary()`).

        levels([float]):    The quantiles' levels.

    The table ``parameters`` has the columns ``name``, ``best`` and
    ``quantiles`` (one per level, the levels in its attribute ``levels``).
    """

    table = numpy.array(
        [
            (name.encode(), best, quantiles)
            for name, (best, quantiles) in parameters.items()
        ],
        dtype=[
            ("name", "S32"),
            ("best", float),
            ("quantiles", float, (len(levels),)),
        ],
    )
    with h5py.File(fname, "a") as output:
        if "parameters" in output:
            del output["parameters"]
        output.create_dataset("parameters", data=table)
        output["parameters"].attrs["levels"] = list(levels)


def _read_region_error_parts(output, provenance, regions):
    """
    Return each region's contribution to each quantile's error, as stored.

    The table ``quantile_parts`` has one row per quantile of the combined
    posterior and region. Among its columns, ``extra_discard`` is how many
    more steps of the region's chain, beyond the region's own discard, were
    skipped for that quantile.

    Files written before commit 798b149 store ``extra_discard`` of small
    regions (sampled by local chains) too large: multiplied by the main
    chain's thinning, though local chains are not thinned. For those files
    (recognized by their ``git_hash``), it is divided back.

    Args:
        output(h5py.File):    The post-processing file.

        provenance(dict):    Its root's attributes.

        regions(dict):    Its regions' attributes.

    Returns:
        [tuple]:    The rows, the quantity decoded.
    """

    parts = output["quantile_parts"][()]
    small = [
        region
        for region, attributes in regions.items()
        if not attributes["large"]
    ]
    if small and not git.Repo(
        path.dirname(path.dirname(path.abspath(__file__)))
    ).is_ancestor(_extra_discard_fix, str(provenance["git_hash"])):
        in_small = numpy.isin(parts["region"], small)
        parts["extra_discard"][in_small] //= int(provenance["thin"])
    return [(row["quantity"].decode(), *row.tolist()[1:]) for row in parts]


def get_extra_discards(region_error_parts):
    """
    Return the most steps any quantile skipped beyond each region's discard.

    The error budget starts a quantile's samples of a region later than the
    region's discard if the quantile only settles later. The release needs
    one set of samples for all quantities, so it starts each region at its
    latest start (TEC-156 comment of 2026-12-05).

    Args:
        region_error_parts([tuple]):    The ``quantile_parts`` rows of the
            results (see `read_results()`): the region
            third, the extra discard last, in the steps of the region's
            chain.

    Returns:
        dict:    The largest extra discard of each region.
    """

    extra_discards = {}
    for row in region_error_parts:
        extra_discards[row[2]] = max(extra_discards.get(row[2], 0), row[-1])
    return extra_discards


def read_results(fname, chain_steps=None):
    """
    Read a target's post-processing results.

    Args:
        fname(str):    The post-processing file.

        chain_steps(int or None):    The samples file's current length. If
            given, results for a chain of another length are refused: they
            are stale.

    Returns:
        dict:    ``provenance`` (the root's attributes), ``labels``,
        ``regions`` (as given to `write_results()`), ``quantiles``
        (quantity, level, value, error, error_upper, error_unlimited,
        converged) per quantile of the combined posterior, and
        ``quantile_parts``, each region's part of it (the columns of
        ``_quantile_parts_dtype``), and ``parameters``: the ``levels`` and,
        per parameter, its best value and quantiles (``values``; see
        `write_parameters()`).

    Raises:
        RuntimeError:    If the results are stale.
    """

    with h5py.File(fname, "r") as output:
        provenance = dict(output.attrs)
        if chain_steps is not None and provenance["chain_steps"] != chain_steps:
            raise RuntimeError(
                f"{fname} has results for {provenance['chain_steps']} steps of "
                f"the chain, which now has {chain_steps}: post-process again."
            )
        regions = {}
        for region in provenance.pop("regions"):
            group = output[f"regions/{region}"]
            regions[int(region)] = dict(group.attrs)
            # A small region's local chain: its discard, whether its
            # log-probability converged (see `local_chain.run_local_chain()`),
            # its walkers and its proposals that would have left the region.
            chain_name = regions[int(region)].get("local_chain")
            if chain_name is not None and chain_name in output:
                regions[int(region)]["local_chain_attrs"] = {
                    name: output[chain_name].attrs[name]
                    for name in (
                        "discard",
                        "log_prob_converged",
                        "nwalkers",
                        "outside_fraction",
                    )
                    if name in output[chain_name].attrs
                }
            if "convergence" in group:
                regions[int(region)]["convergence"] = [
                    (row["quantity"].decode(), *row.tolist()[1:])
                    for row in group["convergence"][()]
                ]
        return {
            "provenance": provenance,
            "labels": output["labels"][()],
            "regions": regions,
            "quantiles": [
                (row["quantity"].decode(), *row.tolist()[1:])
                for row in output["quantiles"][()]
            ],
            "quantile_parts": _read_region_error_parts(
                output, provenance, regions
            ),
            "parameters": {
                "levels": list(output["parameters"].attrs["levels"]),
                "values": {
                    row["name"].decode(): (
                        float(row["best"]),
                        row["quantiles"].tolist(),
                    )
                    for row in output["parameters"][()]
                },
            },
        }
