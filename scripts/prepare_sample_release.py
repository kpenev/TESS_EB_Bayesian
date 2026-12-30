#!/usr/bin/env python3
"""
Write the public release file of post-processed targets (TEC-156).

The release holds equally weighted samples of the combined posterior: each
group (a region of the post-processing) contributes samples in proportion to
its weight, drawn from its samples after their discard (the main chain's for
a large region, its confined local chain's for a small one): each walker's
share, evenly spaced along its chain.
The header gives each group's weight and its uncertainties; the GROUPS
extension gives, per group, each parameter's median, percentiles at -1 and +1
sigma of a normal distribution and value at the group's maximum posterior.
Groups are numbered from 1 in decreasing weight; groups whose share rounds to
no sample are left out and the weights of the rest renormalized (TEC-156
comment of 2026-12-05).

Without TIC IDs it releases every target with status release (8). A target
at release then gets its rows in the region table (see `region_table`) and
the status finished (9); a target that fails keeps its status, and the
others go on (TEC-156 comment of 2026-12-06).

Finally, the release files of finished targets are zipped 100 at a time and
each zip is uploaded to the draft of the Zenodo record (see
release_archive.py, TEC-160).
"""

import pickle
import sys
import traceback
from glob import glob
from os import path

import numpy
from astropy import units as u
from astropy.io import fits
from astropy.table import QTable
from general_purpose_python_modules import ensure_directory
from scipy.stats import norm
from sqlalchemy import select

from bui.db_interface import Session
from bui.select_ticids.data_model import (
    get_ticid_select_tables,
    status_values,
)
from command_line_util import create_parser
from hacked_emcee_hdf5_backend import HDFBackend
from mcmc_sampling import get_isochrone_interpolation
from postprocess import parse_command_line as parse_postprocess_args
from postprocess_results import get_extra_discards, read_results
import paths
from region_table import get_region_rows, replace_target_rows
from release_archive import archive_releases
from release_check import check_quantiles, write_check
from sample_params import SampleParams, param_units, param_descriptions


def parse_command_line(args=None):
    """Return the command line configuration."""

    parser = create_parser()
    parser.add_argument(
        "tic_id_list",
        nargs="*",
        type=int,
        help="The TIC IDs for which to prepare a release of the samples "
        "(default: every target with status release). Only targets with "
        "status release get rows in the region table and the status "
        "finished.",
    )
    parser.add_argument(
        "--review-table",
        default="sample_prsa",
        help="The BUI table of the reviewed TICs.",
    )
    parser.add_argument(
        "--region-table-fname",
        default=paths.region_table,
        help="The table of the released targets' regions (see "
        "region_table.py).",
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
        help="Write the release files again even if they are newer than the "
        "samples and post-processing files (they are kept otherwise).",
    )
    parser.add_argument(
        "--batch-fname-pattern",
        default=paths.release_batch,
        help="The filename pattern of the zips of release files uploaded to "
        "Zenodo (see release_archive.py).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="How many release files each zip holds.",
    )
    parser.add_argument(
        "--partial-batch",
        action="store_true",
        help="Also zip and upload the finished targets' release files left "
        "over once full batches are made (fewer than --batch-size).",
    )
    parser.add_argument(
        "--record-batch",
        default=None,
        help="A zip of release files made by hand to record as the next batch "
        "(its file name must be the next batch's), e.g. release000.zip.",
    )
    parser.add_argument(
        "--zenodo-record",
        type=int,
        default=23042526,
        help="The Zenodo record whose draft gets the zips.",
    )
    parser.add_argument(
        "--zenodo-token-file",
        default="~/.zenodo_token",
        help="A file holding a Zenodo API token with scope deposit:write.",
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


def check_all_weighed(provenance, postprocess_fname):
    """
    Refuse results that leave small regions without weights.

    Their local chains wait for more main-chain sampling (see
    `extensions.weigh_large_regions()`), so the results are not the whole
    posterior. A missing weight never counts as zero.

    Args:
        provenance(dict):    The root's attributes of the post-processing
            file; those from before local chains could wait have no
            ``unweighed_regions``: all their regions have weights.

        postprocess_fname(str):    The post-processing file.

    Raises:
        RuntimeError:    If a region has no weight.
    """

    unweighed = numpy.asarray(provenance.get("unweighed_regions", ())).tolist()
    if unweighed:
        raise RuntimeError(
            f"{postprocess_fname} has no weights for small regions "
            f"{unweighed}: their local chains wait for more main-chain "
            "sampling. Sample more, or accept a larger error in the review "
            "and post-process again."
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


def get_region_samples(
    region, attributes, main_chain, postprocess_fname, positions=False
):
    """
    Return a region's samples after its discard and extra discard.

    Args:
        region(int):    The region.

        attributes(dict):    Its attributes (see
            `postprocess_results.read_results()`), with ``extra_discard``:
            the steps of the region's chain to skip after its discard (see
            `read_target()`).

        main_chain((array, array, array, int)):    The main chain's blobs (or
            positions) and log-probabilities after the burn-in (thinned), the
            region of each of those positions, and the thinning.

        postprocess_fname(str):    The post-processing file, which holds the
            local chains.

        positions(bool):    Return the positions (sampling coordinates)
            instead of the blobs; ``main_chain`` must then hold positions.

    Returns:
        (array, array, array):    The blobs (or positions), shape (samples,
        parameters), the log-probabilities and the walker of the samples, in
        the order of the chain's steps.
    """

    if "local_chain" in attributes:
        discard = int(attributes["local_chain_attrs"]["discard"])
        discard += int(attributes["extra_discard"])
        local_chain = HDFBackend(
            postprocess_fname, name=attributes["local_chain"], read_only=True
        )
        values = (
            local_chain.get_chain(discard=discard)
            if positions
            else local_chain.get_blobs(discard=discard)
        )
        return (
            values.reshape(-1, values.shape[-1]),
            local_chain.get_log_prob(discard=discard).ravel(),
            numpy.tile(numpy.arange(values.shape[1]), values.shape[0]),
        )
    values, log_prob, labels, thin = main_chain
    # Both discards are in steps after the burn-in, multiples of the thinning.
    start = (
        int(attributes["discard"]) + int(attributes["extra_discard"])
    ) // thin
    in_region = labels[start:] == region
    return (
        values[start:][in_region],
        log_prob[start:][in_region],
        numpy.nonzero(in_region)[1],
    )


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
            is now, did not finish cleanly, or left regions without weights.
    """

    check_no_unsaved_steps(postprocess_fname)
    backend = HDFBackend(samples_fname, read_only=True)
    results = read_results(postprocess_fname, backend.iteration)
    check_all_weighed(results["provenance"], postprocess_fname)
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


def is_up_to_date(release_fname, source_fnames):
    """Return whether a release file exists and is newer than its sources."""

    return path.exists(release_fname) and path.getmtime(release_fname) > max(
        path.getmtime(fname) for fname in source_fnames
    )


def check_kept_release(release_fname, groups):
    """
    Refuse a release file kept from an earlier run unless it has the groups.

    Args:
        release_fname(str):    The release file.

        groups([dict]):    The groups the release would have now (see
            `get_groups()`).

    Raises:
        RuntimeError:    If the file's number of groups, a group's weight or
            its number of samples differs from ``groups``.
    """

    with fits.open(release_fname) as release:
        header = release["SAMPLES"].header
        counts = numpy.bincount(
            release["SAMPLES"].data["group"], minlength=len(groups) + 1
        )
    found = (header["NGROUPS"], counts.size - 1)
    if found != (len(groups), len(groups)) or not all(
        numpy.isclose(header[f"GRPWGT{group['group']}"], group["weight"])
        and counts[group["group"]] == group["count"]
        for group in groups
    ):
        raise RuntimeError(
            f"{release_fname} does not have the groups of the current "
            "post-processing (number, weights or samples): write it again "
            "with --overwrite."
        )


def get_table_rows(target, fnames, groups):
    """
    Return the region table's rows of a target (see `region_table`).

    Args:
        target((dict, tuple)):    The target's results and main chain, as
            `read_target()` returns them.

        fnames((str, str)):    The samples file and the post-processing file.

        groups([dict]):    The groups of the release (see `get_groups()`).

    Returns:
        [dict]:    See `region_table.get_region_rows()`.
    """

    results, main_chain = target
    provenance = results["provenance"]
    positions = HDFBackend(fnames[0], read_only=True).get_chain(
        discard=int(provenance["burn_in"]), thin=int(provenance["thin"])
    )
    return get_region_rows(
        results,
        main_chain[2],
        {
            region: get_region_samples(
                region,
                attributes,
                (positions, *main_chain[1:]),
                fnames[1],
                positions=True,
            )[:2]
            for region, attributes in results["regions"].items()
        },
        groups,
        # Not recorded in the post-processing file; never changed.
        parse_postprocess_args(["0"]).bridge_draws,
    )


def get_status(tic_id, config):
    """Return a target's status in the review table."""

    # This is actually a class
    # pylint: disable=invalid-name
    SelectTable = get_ticid_select_tables(config.review_table, must_exist=True)[
        0
    ]
    # pylint: enable=invalid-name
    with Session.begin() as db_session:  # pylint: disable=no-member
        return db_session.get(SelectTable, tic_id).status


def set_finished(tic_id, config):
    """Set a target's status from release to finished (8 -> 9)."""

    # This is actually a class
    # pylint: disable=invalid-name
    SelectTable = get_ticid_select_tables(config.review_table, must_exist=True)[
        0
    ]
    # pylint: enable=invalid-name
    with Session.begin() as db_session:  # pylint: disable=no-member
        entry = db_session.get(SelectTable, tic_id)
        if entry.status != status_values["release"]:
            raise RuntimeError(
                f"TIC {tic_id} changed status to {entry.status} while it was "
                "being released."
            )
        entry.status = status_values["finished"]


def release_target(tic_id, config):
    """
    Release one target: its release file, then for a target at release (8)
    its rows of the region table and the status finished (9).

    A release file newer than the target's samples and post-processing files
    is kept (unless ``config.overwrite``), after checking that it has the
    groups of the current post-processing; otherwise it is written (TEC-156
    comment of 2026-12-06).

    Args:
        tic_id(int):    The target.

        config:    The command line configuration.

    Returns:
        ([dict], bool):    The groups (see `get_groups()`), and whether the
        release file was kept.
    """

    fnames = (
        config.samples_fname_pattern.format(tic_id=tic_id),
        config.postprocess_fname_pattern.format(tic_id=tic_id),
    )
    release_fname = config.release_fname_pattern.format(tic_id=tic_id)
    target = read_target(*fnames)
    groups = get_groups(target[0]["regions"], config.release_samples)
    kept = not config.overwrite and is_up_to_date(release_fname, fnames)
    if kept:
        check_kept_release(release_fname, groups)
    else:
        create_release(tic_id, target, groups, config)
    if get_status(tic_id, config) == status_values["release"]:
        replace_target_rows(
            config.region_table_fname,
            tic_id,
            get_table_rows(target, fnames, groups),
        )
        set_finished(tic_id, config)
    return groups, kept


def create_release(tic_id, target, groups, config):
    """
    Write the release file of one target.

    Args:
        tic_id(int):    The target.

        target((dict, tuple)):    Its results and main chain, as
            `read_target()` returns them.

        groups([dict]):    The groups of the release (see `get_groups()`).

        config:    The command line configuration.
    """

    samples_fname = config.samples_fname_pattern.format(tic_id=tic_id)
    postprocess_fname = config.postprocess_fname_pattern.format(tic_id=tic_id)
    results, main_chain = target
    region_samples = {
        region: get_region_samples(
            region, attributes, main_chain, postprocess_fname
        )
        for region, attributes in results["regions"].items()
    }
    released, summaries, header = draw_release(tic_id, groups, region_samples)
    check_release(
        (tic_id, config.check_fname_pattern.format(tic_id=tic_id)),
        results,
        {
            region: samples[:2]  # Without the walkers.
            for region, samples in region_samples.items()
        },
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


def draw_release(tic_id, groups, region_samples):
    """
    Draw each group's released samples.

    Args:
        tic_id(int):    The target (for error messages).

        groups([dict]):    The groups (see `get_groups()`).

        region_samples(dict):    Each region's samples after its start, with
            their walkers (see `get_region_samples()`).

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
        blobs, log_prob, walkers = region_samples[group["region"]]
        if group["count"] > blobs.shape[0]:
            raise RuntimeError(
                f"TIC {tic_id}: group {group['group']} (region "
                f"{group['region']}) has {blobs.shape[0]} samples, fewer "
                f"than its share of {group['count']}."
            )
        # Walker by walker, each in step order: the evenly spaced draws then
        # take each walker's share (to within one sample) evenly spaced along
        # its chain. In step order they took the same walkers again and
        # again, up to 9 times the noise of independent draws away from the
        # samples (TEC-156 comment of 2026-12-06 on the draws).
        order = numpy.argsort(walkers, kind="stable")
        drawn = draw_evenly(group["count"], blobs[order], log_prob[order])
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


def get_release_targets(config):
    """Return the targets with status release (8), by TIC ID."""

    # This is actually a class
    # pylint: disable=invalid-name
    SelectTable = get_ticid_select_tables(config.review_table, must_exist=True)[
        0
    ]
    # pylint: enable=invalid-name
    with Session.begin() as db_session:  # pylint: disable=no-member
        return db_session.scalars(
            select(SelectTable.id)
            .where(SelectTable.status == status_values["release"])
            .order_by(SelectTable.id)
        ).all()


def main(config):
    """
    Release the targets, continuing past failures; exit 1 if any failed.

    A failed target keeps its status (TEC-156 comment of 2026-12-06). Then the
    release files of finished targets are zipped in batches and uploaded to
    Zenodo (see `release_archive.archive_releases()`), after all statuses are
    set, so a failure there changes none of them (TEC-160).
    """

    tic_ids = config.tic_id_list or get_release_targets(config)
    failed = []
    for tic_id in tic_ids:
        release_fname = config.release_fname_pattern.format(tic_id=tic_id)
        try:
            groups, kept = release_target(tic_id, config)
        except Exception:  # pylint: disable=broad-exception-caught
            traceback.print_exc()
            failed.append(tic_id)
            continue
        print(
            f"TIC {tic_id}: {'kept' if kept else 'wrote'} {release_fname!r}, "
            "groups (number: region, weight, samples): "
            + ", ".join(
                f"{group['group']}: {group['region']}, {group['weight']:.4g}, "
                f"{group['count']}"
                for group in groups
            )
        )
    print(f"Released {len(tic_ids) - len(failed)} of {len(tic_ids)} targets.")
    if failed:
        print(
            f"{len(failed)} failed (status unchanged): "
            + " ".join(str(tic_id) for tic_id in failed)
        )
    archive_releases(config)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main(parse_command_line())
