#!/usr/bin/env python3
"""
Write the public release file of post-processed targets (TEC-156).

The release holds equally weighted samples of the combined posterior: each
group (a region of the post-processing) contributes samples in proportion to
its weight, drawn evenly spaced from its samples after their discard (the
main chain's for a large region, its confined local chain's for a small one).
The header gives each group's weight and its uncertainties; the GROUPS
extension gives, per group, each parameter's median, percentiles at -1 and +1
sigma of a normal distribution and value at the group's maximum posterior.
Groups are numbered from 1 in decreasing weight; groups whose share rounds to
no sample are left out and the weights of the rest renormalized (TEC-156
comment of 2026-12-05).
"""

import pickle
from glob import glob
from os import path

import numpy
from astropy import units as u
from astropy.io import fits
from astropy.table import QTable
from general_purpose_python_modules import ensure_directory
from scipy.stats import norm

from command_line_util import create_parser
from hacked_emcee_hdf5_backend import HDFBackend
from mcmc_sampling import get_isochrone_interpolation
from postprocess_results import read_results
import paths
from release_check import check_quantiles, write_check
from sample_params import SampleParams, param_units, param_descriptions


def parse_command_line(args=None):
    """Return the command line configuration."""

    parser = create_parser()
    parser.add_argument(
        "tic_id_list",
        nargs="+",
        type=int,
        help="The TIC IDs for which to prepare a release of the samples.",
    )
    parser.add_argument(
        "--samples-fname-pattern",
        default=paths.samples,
        help="The filename pattern where samples were saved.",
    )
    parser.add_argument(
        "--postprocess-fname-pattern",
        default=paths.postprocess,
        help="The filename pattern of the post-processing results.",
    )
    parser.add_argument(
        "--release-fname-pattern",
        default=paths.release,
        help="The filename pattern to create for each TIC ID.",
    )
    parser.add_argument(
        "--check-fname-pattern",
        default=paths.release_check,
        help="The filename pattern of the check of each release against its "
        "post-processing (a PDF, not part of the release).",
    )
    parser.add_argument(
        "--release-samples",
        type=int,
        default=100000,
        help="The number of samples in each release file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing release files instead of skipping them.",
    )
    return parser.parse_args(args)


def check_no_unsaved_steps(postprocess_fname):
    """
    Refuse post-processing whose local chains have steps not in its file.

    Each local chain buffers its steps in an unsaved-steps file next to the
    post-processing file, and saves them at the end of its run (see
    `local_chain.run_local_chain()`), leaving the buffer with only the
    iteration it starts at. Steps still in a buffer mean the run did not
    finish cleanly; the release reads only the file.

    Args:
        postprocess_fname(str):    The post-processing file.

    Raises:
        RuntimeError:    If a buffer holds steps.
    """

    for buffer_fname in glob(
        f"{path.splitext(postprocess_fname)[0]}*.unsaved_steps"
    ):
        records = 0
        with open(buffer_fname, "rb") as buffer_file:
            while True:
                try:
                    pickle.load(buffer_file)
                except EOFError:
                    break
                records += 1
        if records > 1:
            raise RuntimeError(
                f"{buffer_fname} holds {records - 1} steps not saved to "
                f"{postprocess_fname}: the post-processing did not finish "
                "cleanly; post-process again."
            )


def get_groups(regions, num_samples):
    """
    Return the groups of the release: the regions with released samples.

    Args:
        regions(dict):    The post-processing regions (see
            `postprocess_results.read_results()`).

        num_samples(int):    The number of samples to release.

    Returns:
        [dict]:    In decreasing weight, for each region whose share rounds
        to at least one sample (largest remainder, so the counts add up to
        ``num_samples``): its number in the release (``group``, from 1),
        ``region`` (internal number), ``count``, ``weight`` (renormalized
        over these groups) and its uncertainties ``weight_lower`` and
        ``weight_upper``.
    """

    ordered = sorted(
        regions.items(), key=lambda item: item[1]["weight"], reverse=True
    )
    weights = numpy.array([attributes["weight"] for _, attributes in ordered])
    shares = weights / weights.sum() * num_samples
    counts = numpy.floor(shares).astype(int)
    counts[numpy.argsort(counts - shares)[: num_samples - counts.sum()]] += 1
    kept = [
        (region, attributes, int(count))
        for (region, attributes), count in zip(ordered, counts)
        if count > 0
    ]
    total = sum(attributes["weight"] for _, attributes, _ in kept)
    return [
        {
            "group": number,
            "region": region,
            "count": count,
            "weight": attributes["weight"] / total,
            "weight_lower": attributes["weight"]
            / total
            * (1.0 - numpy.exp(-attributes["log_weight_error_lower"])),
            "weight_upper": attributes["weight"]
            / total
            * (numpy.exp(attributes["log_weight_error_upper"]) - 1.0),
        }
        for number, (region, attributes, count) in enumerate(kept, start=1)
    ]


def get_extra_discards(region_error_parts):
    """
    Return the most steps any quantile skipped beyond each region's discard.

    The error budget starts a quantile's samples of a region later than the
    region's discard if the quantile only settles later. The release needs
    one set of samples for all quantities, so it starts each region at its
    latest start (TEC-156 comment of 2026-12-05).

    Args:
        region_error_parts([tuple]):    The ``quantile_parts`` rows of the
            results (see `postprocess_results.read_results()`): the region
            third, the extra discard last, in the steps of the region's
            chain.

    Returns:
        dict:    The largest extra discard of each region.
    """

    extra_discards = {}
    for row in region_error_parts:
        extra_discards[row[2]] = max(extra_discards.get(row[2], 0), row[-1])
    return extra_discards


def get_region_samples(region, attributes, main_chain, postprocess_fname):
    """
    Return a region's samples after its discard and extra discard.

    Args:
        region(int):    The region.

        attributes(dict):    Its attributes (see
            `postprocess_results.read_results()`), with ``extra_discard``:
            the steps of the region's chain to skip after its discard (see
            `read_target()`).

        main_chain((array, array, array, int)):    The main chain's blobs and
            log-probabilities after the burn-in (thinned), the region of each
            of those positions, and the thinning.

        postprocess_fname(str):    The post-processing file, which holds the
            local chains.

    Returns:
        (array, array):    The blobs, shape (samples, parameters), and the
        log-probabilities of the samples, in the order of the chain's steps.
    """

    if "local_chain" in attributes:
        discard = int(attributes["local_chain_attrs"]["discard"])
        discard += int(attributes["extra_discard"])
        local_chain = HDFBackend(
            postprocess_fname, name=attributes["local_chain"], read_only=True
        )
        blobs = local_chain.get_blobs(discard=discard)
        return (
            blobs.reshape(-1, blobs.shape[-1]),
            local_chain.get_log_prob(discard=discard).ravel(),
        )
    blobs, log_prob, labels, thin = main_chain
    # Both discards are in steps after the burn-in, multiples of the thinning.
    start = (
        int(attributes["discard"]) + int(attributes["extra_discard"])
    ) // thin
    in_region = labels[start:] == region
    return blobs[start:][in_region], log_prob[start:][in_region]


def draw_evenly(count, *samples):
    """
    Return ``count`` samples evenly spaced through the given samples.

    Args:
        count(int):    The number of samples to draw.

        samples(array):    The samples to draw from (all along the first
            axis, which has the same length in each).

    Returns:
        [array]:    The samples drawn from each of ``samples``.
    """

    chosen = numpy.round(
        numpy.linspace(0, samples[0].shape[0] - 1, count)
    ).astype(int)
    return [values[chosen] for values in samples]


def get_group_summary(group, blobs, log_prob):
    """
    Return a group's row of the GROUPS extension.

    Args:
        group(int):    The group's number in the release.

        blobs(array):    All its samples after the discard, shape (samples,
            parameters).

        log_prob(array):    Their log-probabilities.

    Returns:
        dict:    ``group``, and for each parameter its median, the
        percentiles at -1 and +1 sigma of a normal distribution (15.87 and
        84.13) and its value at the highest log-probability (``_median``,
        ``_minus_1sigma``, ``_plus_1sigma`` and ``_max_posterior`` after its
        name).
    """

    row = {"group": group}
    percentiles = numpy.percentile(
        blobs, 100.0 * norm.cdf([0.0, -1.0, 1.0]), axis=0
    )
    best = blobs[numpy.argmax(log_prob)]
    for index, name in enumerate(SampleParams._fields):
        for suffix, value in zip(
            ("median", "minus_1sigma", "plus_1sigma", "max_posterior"),
            (*percentiles[:, index], best[index]),
        ):
            row[f"{name}_{suffix}"] = value * param_units[name]
    return row


def write_release(fname, samples, summaries, header):
    """
    Write a release file.

    Args:
        fname(str):    The file to create.

        samples(QTable):    The released samples (the SAMPLES extension).

        summaries([dict]):    The rows of the GROUPS extension.

        header([(str, object, str)]):    Keywords added to the SAMPLES
            header: name, value and comment.
    """

    samples_hdu = fits.table_to_hdu(samples)
    samples_hdu.name = "SAMPLES"
    for card in header:
        samples_hdu.header[card[0]] = card[1:]
    groups_hdu = fits.table_to_hdu(QTable(rows=summaries))
    groups_hdu.name = "GROUPS"
    ensure_directory(fname)
    fits.HDUList([fits.PrimaryHDU(), samples_hdu, groups_hdu]).writeto(
        fname, overwrite=True
    )


def read_target(samples_fname, postprocess_fname):
    """
    Return a target's post-processing results and the main chain they label.

    Args:
        samples_fname(str):    The samples file.

        postprocess_fname(str):    The post-processing file.

    Returns:
        (dict, tuple):    The results (see
        `postprocess_results.read_results()`), each region's attributes
        with its ``extra_discard`` added (see `get_extra_discards()`), and
        the main chain as `get_region_samples()` takes it.

    Raises:
        RuntimeError:    If the post-processing is not for the chain as it
            is now, or did not finish cleanly.
    """

    check_no_unsaved_steps(postprocess_fname)
    backend = HDFBackend(samples_fname, read_only=True)
    results = read_results(postprocess_fname, backend.iteration)
    extra_discards = get_extra_discards(results["quantile_parts"])
    for region, attributes in results["regions"].items():
        attributes["extra_discard"] = extra_discards.get(region, 0)
    burn_in, thin = (
        int(results["provenance"][key]) for key in ("burn_in", "thin")
    )
    labels = numpy.asarray(results["labels"])
    blobs = backend.get_blobs(discard=burn_in, thin=thin)
    if blobs.shape[:2] != labels.shape:
        raise RuntimeError(
            f"{postprocess_fname} labels {labels.shape} positions, the chain "
            f"has {blobs.shape[:2]} after the burn-in."
        )
    return results, (
        blobs,
        backend.get_log_prob(discard=burn_in, thin=thin),
        labels,
        thin,
    )


def create_release(tic_id, config):
    """
    Write the release file of one target.

    Args:
        tic_id(int):    The target.

        config:    The command line configuration.

    Returns:
        [dict]:    The groups (see `get_groups()`), each with its number in
        the release (``group``).
    """

    samples_fname = config.samples_fname_pattern.format(tic_id=tic_id)
    postprocess_fname = config.postprocess_fname_pattern.format(tic_id=tic_id)
    results, main_chain = read_target(samples_fname, postprocess_fname)
    region_samples = {
        region: get_region_samples(
            region, attributes, main_chain, postprocess_fname
        )
        for region, attributes in results["regions"].items()
    }
    groups = get_groups(results["regions"], config.release_samples)
    released, summaries, header = draw_release(tic_id, groups, region_samples)
    check_release(
        (tic_id, config.check_fname_pattern.format(tic_id=tic_id)),
        results,
        region_samples,
        released,
    )
    samples = QTable(
        rows=released["blobs"],
        names=SampleParams._fields,
        units=param_units,
        descriptions=param_descriptions,
    )
    samples.add_column(
        released["log_prob"] * u.dimensionless_unscaled, name="log_prob"
    )
    samples.add_column(released["group"], name="group")
    write_release(
        config.release_fname_pattern.format(tic_id=tic_id),
        samples,
        summaries,
        [
            (
                "ISOINTRP",
                get_isochrone_interpolation(samples_fname),
                "isochrone interpolation (linear or pchip)",
            )
        ]
        + header,
    )
    return groups


def draw_release(tic_id, groups, region_samples):
    """
    Draw each group's released samples.

    Args:
        tic_id(int):    The target (for error messages).

        groups([dict]):    The groups (see `get_groups()`).

        region_samples(dict):    Each region's samples after its start (see
            `get_region_samples()`).

    Returns:
        (dict, [dict], [tuple]):    The released ``blobs``, ``log_prob`` and
        ``group`` of each sample; the rows of the GROUPS extension (see
        `get_group_summary()`); and the header keywords of the groups (see
        `write_release()`).

    Raises:
        RuntimeError:    If a group has fewer samples than its share.
    """

    released = {"blobs": [], "log_prob": [], "group": []}
    summaries = []
    header = [("NGROUPS", len(groups), "number of groups (separate solutions)")]
    for group in groups:
        blobs, log_prob = region_samples[group["region"]]
        if group["count"] > blobs.shape[0]:
            raise RuntimeError(
                f"TIC {tic_id}: group {group['group']} (region "
                f"{group['region']}) has {blobs.shape[0]} samples, fewer "
                f"than its share of {group['count']}."
            )
        drawn = draw_evenly(group["count"], blobs, log_prob)
        released["blobs"].append(drawn[0])
        released["log_prob"].append(drawn[1])
        released["group"].append(
            numpy.full(group["count"], group["group"], dtype=numpy.int16)
        )
        summaries.append(get_group_summary(group["group"], blobs, log_prob))
        header.extend(
            [
                (
                    f"GRPWGT{group['group']}",
                    group["weight"],
                    f"weight of group {group['group']}",
                ),
                (
                    f"GRPWLO{group['group']}",
                    group["weight_lower"],
                    f"lower uncertainty of GRPWGT{group['group']}",
                ),
                (
                    f"GRPWHI{group['group']}",
                    group["weight_upper"],
                    f"upper uncertainty of GRPWGT{group['group']}",
                ),
            ]
        )
    return (
        {name: numpy.concatenate(values) for name, values in released.items()},
        summaries,
        header,
    )


def check_release(target, results, region_samples, released):
    """
    Write the release's check, and refuse the release if it has a bug.

    See `release_check`: the check file is written in any case; the release
    is refused if at any reviewed quantile it is further from its reference
    than its sampling noise allows.

    Args:
        target((int, str)):    The TIC ID and the check file to create.

        results(dict):    The post-processing results (see
            `postprocess_results.read_results()`).

        region_samples(dict):    Each region's samples after its start (see
            `get_region_samples()`).

        released(dict):    The released samples (see `draw_release()`).

    Raises:
        RuntimeError:    If a deviation exceeds its limit.
    """

    tic_id, check_fname = target
    reference = (
        region_samples,
        {
            region: attributes["weight"]
            for region, attributes in results["regions"].items()
        },
    )
    deviations = check_quantiles(
        results["quantiles"],
        reference,
        (released["blobs"], released["log_prob"]),
    )
    write_check(
        check_fname,
        f"TIC {tic_id}: release vs post-processing",
        (
            *reference,
            # Files from before the review settings were recorded were all
            # post-processed with the limit 0.01.
            float(results["provenance"].get("convergence_max_error", 0.01)),
        ),
        released["blobs"],
        deviations,
    )
    failed = [row for row in deviations if abs(row[3]) > row[4]]
    for quantity, level, from_level, from_reference, limit in deviations:
        print(
            f"TIC {tic_id} {quantity} {level:g} quantile: release "
            f"{from_level:+.4f} from the level, {from_reference:+.4f} from "
            f"the reference (limit {limit:.4f})"
            + (": TOO FAR" if abs(from_reference) > limit else "")
        )
    if failed:
        raise RuntimeError(
            f"TIC {tic_id}: the release is further from its reference than "
            f"its sampling noise allows at {len(failed)} reviewed "
            f"quantiles; see {check_fname!r}."
        )


def main(config):
    """Avoid polluting global namespace."""

    for tic_id in config.tic_id_list:
        release_fname = config.release_fname_pattern.format(tic_id=tic_id)
        if path.exists(release_fname) and not config.overwrite:
            print(f"Skipping {tic_id}: {release_fname!r} exists.")
            continue
        groups = create_release(tic_id, config)
        print(
            f"TIC {tic_id}: wrote {release_fname!r}, groups (number: region, "
            "weight, samples): "
            + ", ".join(
                f"{group['group']}: {group['region']}, {group['weight']:.4g}, "
                f"{group['count']}"
                for group in groups
            )
        )


if __name__ == "__main__":
    main(parse_command_line())
