#!/usr/bin/env python3
"""
Fill in the region table's "how it was found" columns that are blank.

Post-processing files written before the split dips, crossing rates and
closest approaches were stored lack them, so the release leaves those columns
of the region table blank (see `region_table`). For each target with such
rows this redoes the grouping of its main chain with its post-processing
file's settings, checks that it gives the stored grouping (the target is
refused otherwise), and fills them in. The post-processing files are not
changed (TEC-156 comment of 2026-12-06). Rerun it after releases from older
post-processing files.
"""

import logging
from multiprocessing import Pool

import h5py
import numpy

from command_line_util import create_parser
from main_chain import MainChain
import paths
from postprocess import parse_command_line as parse_postprocess_args
from region_table import read_table, write_table
from slow_directions import get_window
from walker_groups import find_groups, get_found_by, get_found_details

_logger = logging.getLogger(__name__)

# The columns each kind of region has, filled in by this script.
details_columns = {
    "split": ("split_dips", "split_crossing_rates"),
    "isolated": ("closest_approach",),
}


def parse_command_line():
    """Return the command line configuration."""

    parser = create_parser()
    parser.add_argument(
        "--region-table-fname",
        default=paths.region_table,
        help="The table of the released targets' regions.",
    )
    parser.add_argument(
        "--postprocess-fname-pattern",
        default=paths.postprocess,
        help="The filename pattern of the post-processing results.",
    )
    parser.add_argument(
        "--num-parallel",
        type=int,
        default=4,
        help="How many targets to regroup at once (each needs several GB).",
    )
    return parser.parse_args()


def needs_details(row):
    """Return whether a table row lacks its "how it was found" columns."""

    return any(
        row[column] == "" for column in details_columns.get(row["found_by"], ())
    )


def get_details(tic_id, postprocess_fname):
    """
    Redo a target's grouping and return each region's found details.

    Args:
        tic_id(int):    The target.

        postprocess_fname(str):    Its post-processing file.

    Returns:
        dict:    By region, as `walker_groups.get_found_details()` returns.

    Raises:
        RuntimeError:    If the chain grew since the post-processing, or the
            grouping differs from the stored one.
    """

    with h5py.File(postprocess_fname, "r") as results:
        provenance = dict(results.attrs)
        stored = results["labels"][()]
    config = parse_postprocess_args(
        [
            str(tic_id),
            "--burn-in",
            str(provenance["burn_in"]),
            "--thin",
            str(provenance["thin"]),
            "--seed",
            str(provenance["seed"]),
            # This runs in a worker process, which cannot start others.
            "--num-parallel",
            "1",
        ]
    )
    main_chain = MainChain(config)
    if main_chain.backend.iteration != provenance["chain_steps"]:
        raise RuntimeError(
            f"TIC {tic_id}: the chain has {main_chain.backend.iteration} "
            f"steps, its post-processing {provenance['chain_steps']}."
        )
    window = get_window(main_chain.positions, config.thin)
    grouping = find_groups(main_chain.positions[-window:], config)
    # The stored labels are the regions: excursions in small regions were
    # given to large ones (TEC-161), so only the other positions must match.
    if not numpy.array_equal(
        grouping[0][~grouping[4]], stored[-window:][~grouping[4]]
    ):
        raise RuntimeError(
            f"TIC {tic_id}: the grouping redone differs from the stored one."
        )
    details = {}
    for region in provenance["regions"]:
        found_by = get_found_by(int(region), *grouping[:2])
        details[int(region)] = get_found_details(
            int(region), found_by, grouping[:4]
        )
    return details


def _get_details_or_error(arguments):
    """Return (TIC, details) or (TIC, error message), for a worker pool."""

    tic_id, postprocess_fname = arguments
    try:
        return tic_id, get_details(tic_id, postprocess_fname)
    except Exception as error:  # pylint: disable=broad-exception-caught
        return tic_id, f"{type(error).__name__}: {error}"


def main(config):
    """Fill in the blank columns, saving the table after each target."""

    rows = read_table(config.region_table_fname)
    tic_ids = sorted({int(row["tic_id"]) for row in rows if needs_details(row)})
    _logger.info("%d targets have rows to fill in.", len(tic_ids))
    failed = {}
    with Pool(config.num_parallel) as pool:
        for tic_id, details in pool.imap_unordered(
            _get_details_or_error,
            [
                (tic_id, config.postprocess_fname_pattern.format(tic_id=tic_id))
                for tic_id in tic_ids
            ],
        ):
            if isinstance(details, str):
                _logger.error("TIC %d: %s", tic_id, details)
                failed[tic_id] = details
                continue
            # Re-read: other targets' rows may have been released meanwhile.
            rows = read_table(config.region_table_fname)
            for row in rows:
                if int(row["tic_id"]) == tic_id and needs_details(row):
                    row.update(details[int(row["region"])])
            write_table(config.region_table_fname, rows)
            _logger.info("TIC %d: filled in.", tic_id)
    _logger.info(
        "Filled in %d of %d targets.", len(tic_ids) - len(failed), len(tic_ids)
    )
    if failed:
        raise SystemExit(
            "Failed: "
            + ", ".join(f"{tic} ({why})" for tic, why in failed.items())
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # The grouping logs every split and group.
    logging.getLogger("walker_groups").setLevel(logging.WARNING)
    main(parse_command_line())
