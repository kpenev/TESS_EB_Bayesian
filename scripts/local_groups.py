"""
Divide the small regions whose local chains show separate groups (TEC-164).

The few walkers of a small group in the main chain may have moved too little
to tell slow walkers in one place from walkers stuck in several. The region's
local chain has more walkers and starts from the positions of all of them, so
once it is long enough, its samples show which belong together.
"""

import logging
from argparse import Namespace
from os import path, remove

import h5py
import numpy
from scipy.spatial import cKDTree

from local_chain import get_backend, get_group_input, starts_group
from walker_distances import whiten
from walker_groups import find_groups, has_explored

_logger = logging.getLogger(__name__)

_divided_labels = "divided_labels"


def load_divisions(config):
    """
    Return the labels of the main chain after the divisions made so far.

    Args:
        config:    The command line configuration.

    Returns:
        array or None:    The group of each position in the window the groups
        were found from, as `divide_regions()` stored them; None if there are
        no divisions.
    """

    fname = config.postprocess_fname_pattern.format(tic_id=config.tic_id)
    with h5py.File(fname, "r") as results:
        if _divided_labels not in results:
            return None
        return numpy.asarray(results[_divided_labels], dtype=int)


def _assign_to_groups(chain, chain_labels, positions, walkers):
    """
    Divide a region's main-chain positions by the groups of its local chain.

    Each position goes to the group of the nearest sample. A group only counts
    if some main-chain walker has most of its positions there: local chains
    start from the positions of every walker, so a separate place holds more
    than a local walker that is stuck for a while.

    Args:
        chain(array):    The local chain, shape (steps, walkers, parameters).

        chain_labels(array):    The group of each of its positions, shape
            (steps, walkers).

        positions(array):    The main-chain positions, one per row.

        walkers(array):    The walker of each.

    Returns:
        array or None:    The group of each main-chain position, or None if
        they all belong to one.
    """

    samples, index = numpy.unique(
        chain.reshape(-1, chain.shape[-1]), axis=0, return_index=True
    )
    owners = chain_labels.ravel()[index]
    transform = whiten(samples)
    samples = transform(samples)
    distinct, index = numpy.unique(positions, axis=0, return_inverse=True)
    distinct = transform(distinct)

    def find_nearest(groups):
        """Return the group, of those given, nearest to each position."""

        among = numpy.isin(owners, groups)
        nearest = cKDTree(samples[among]).query(distinct)[1]
        return owners[among][nearest][index.ravel()]

    nearest = find_nearest(numpy.unique(owners))
    groups = {
        int(numpy.bincount(nearest[walkers == walker]).argmax())
        for walker in numpy.unique(walkers)
    }
    if len(groups) == 1:
        return None
    return find_nearest(sorted(groups))


def _get_last_positions(chain, in_part, num_positions):
    """
    Return the latest distinct positions of a chain in one of its groups.

    Args:
        chain(array):    The chain, shape (steps, walkers, parameters).

        in_part(array):    Which positions are in the group, shape (steps,
            walkers).

        num_positions(int):    How many to return at most: where the walkers
            now in the group are, and then the ones before.

    Returns:
        array:    The positions, one per row.
    """

    positions = chain[::-1][in_part[::-1]]
    latest = numpy.unique(positions, axis=0, return_index=True)[1]
    return positions[numpy.sort(latest)[:num_positions]]


def _divide_region(main_chain, labels, group_input, region, config):
    """
    Find the separate groups in one small region's local chain.

    Args:
        main_chain(MainChain):    The main chain.

        labels(array):    See `divide_regions()`.

        group_input(dict):    See `local_chain.get_group_input()`.

        region(int):    The region.

        config:    The command line configuration.

    Returns:
        (array, [array]) or None:    The part, numbered from 0, each of the
        region's positions in the window belongs to, and the positions to
        start the local chain of each part from; None if they stay together.
    """

    with h5py.File(group_input["fname"], "r") as results:
        discard = int(results[group_input["chain_name"]].attrs["discard"])
    backend = get_backend(group_input, read_only=True)
    # More steps do not show gaps better, but take longer to search.
    thin = max(1, (backend.iteration - discard) // 5000)
    chain = backend.get_chain(discard=discard, thin=thin)
    if not has_explored(chain, numpy.ones(chain.shape[:2], dtype=bool), region):
        return None
    _logger.info("Searching the local chain of region %d for gaps.", region)
    chain_labels = find_groups(
        chain, Namespace(**{**vars(config), "thin": thin})
    )[0]
    if numpy.unique(chain_labels).size == 1:
        return None
    here = labels == region
    parts = _assign_to_groups(
        chain,
        chain_labels,
        main_chain.positions[-labels.shape[0] :][here],
        numpy.nonzero(here)[1],
    )
    if parts is None:
        _logger.info(
            "Region %d stays whole: all of its main-chain walkers belong to "
            "one group of its local chain.",
            region,
        )
        return None
    groups, numbers = numpy.unique(parts, return_inverse=True)
    return numbers.ravel(), [
        _get_last_positions(
            chain, chain_labels == group, config.local_chain_walkers
        )
        for group in groups
    ]


def _number_parts(parts, region, next_number):
    """
    Return the region number of each part of a divided region.

    Args:
        parts(array):    The part, numbered from 0, of each of the region's
            main-chain positions.

        region(int):    The region divided: the largest part keeps its number.

        next_number(int):    The first number not used by any region: the
            other parts get this and the following ones, largest first.

    Returns:
        array:    The numbers, by part.
    """

    order = numpy.argsort(-numpy.bincount(parts), kind="stable")
    numbers = numpy.empty(order.size, dtype=int)
    numbers[order] = [
        region,
        *range(next_number, next_number + order.size - 1),
    ]
    return numbers


def divide_regions(main_chain, labels, rule, searched, config):
    """
    Divide each small region whose local chain shows separate groups.

    The part with the most main-chain positions keeps the region's number; the
    others get the next free ones, so the numbers have no gaps.

    What the post-processing file holds for the regions before is removed,
    except the local chains of the regions that are not divided. The new
    labels are stored there, so that a rerun continues with them, and so are
    the last positions the divided chains have in each part: the parts' own
    local chains start from those, and need less burn-in.

    Args:
        main_chain(MainChain):    The main chain.

        labels(array):    The group of each position in the window the groups
            were found from (its last steps), shape (steps, walkers).

        rule(RegionRule):    The rule built from them.

        searched(dict):    The number of steps of each region's local chain
            when it was last searched, updated here: a chain is only searched
            again if it grew. Those of divided regions are removed, since
            their numbers then stand for a part, with a chain of its own.

        config:    The command line configuration.

    Returns:
        array or None:    The new labels, or None if no region is divided.
    """

    new_labels = labels.copy()
    kept_chains = {}
    starts = {}
    stale_fnames = []
    for region in rule.small_regions:
        group_input = get_group_input(rule.labels, region, main_chain, config)
        num_steps = get_backend(group_input, read_only=True).iteration
        division = None
        if searched.get(region) != num_steps:
            searched[region] = num_steps
            division = _divide_region(
                main_chain, labels, group_input, region, config
            )
        if division is None:
            kept_chains[region] = group_input["chain_name"]
            continue
        # What the file holds for the region is removed below: none of it is
        # for the part that keeps the number.
        del searched[region]
        numbers = _number_parts(division[0], region, new_labels.max() + 1)
        new_labels[labels == region] = numbers[division[0]]
        starts.update(zip(numbers.tolist(), division[1]))
        stale_fnames.append(group_input["unsaved_steps_fname"])
        _logger.info(
            "Region %d is divided by its local chain into regions %s, with %s "
            "main-chain positions.",
            region,
            numbers.tolist(),
            numpy.bincount(division[0]).tolist(),
        )
    if not stale_fnames:
        return None
    _store_division(
        config.postprocess_fname_pattern.format(tic_id=config.tic_id),
        new_labels,
        kept_chains,
        starts,
    )
    for stale_fname in stale_fnames:
        if path.exists(stale_fname):
            remove(stale_fname)
    return new_labels


def _store_division(fname, labels, kept_chains, starts):
    """
    Store new labels and remove what the file holds for other regions.

    Args:
        fname(str):    The post-processing file.

        labels(array):    See `divide_regions()`.

        kept_chains(dict):    The names of the local chains to keep, by region.

        starts(dict):    The positions to start the local chain of each part
            of the divided regions from, by its number.
    """

    kept = set(kept_chains.values()) | {
        f"{starts_group}/{region}" for region in kept_chains
    }
    kept_groups = {path.dirname(name) for name in kept}
    with h5py.File(fname, "a") as results:
        for name in list(results):
            if name not in kept_groups:
                del results[name]
                continue
            for member in list(results[name]):
                if f"{name}/{member}" not in kept:
                    del results[name][member]
        for region, positions in starts.items():
            results[f"{starts_group}/{region}"] = positions
        results.create_dataset(
            _divided_labels, data=labels.astype(numpy.int32), compression="gzip"
        )


def remove_moved_chains(main_chain, rule, config):
    """
    Remove the local chains with samples now outside of their region.

    Dividing a region can move its boundaries with other small regions a
    little.

    Args:
        main_chain(MainChain):    The main chain.

        rule(RegionRule):    The rule after the division.

        config:    The command line configuration.
    """

    for region in rule.small_regions:
        group_input = get_group_input(rule.labels, region, main_chain, config)
        with h5py.File(group_input["fname"], "a") as results:
            if group_input["chain_name"] not in results:
                continue
            chain = results[group_input["chain_name"]]
            samples = numpy.unique(
                chain["chain"][: chain.attrs["iteration"]].reshape(
                    -1, main_chain.positions.shape[-1]
                ),
                axis=0,
            )
            outside = (rule.classify(samples) != region).sum()
            if outside == 0:
                continue
            del results[group_input["chain_name"]]
        if path.exists(group_input["unsaved_steps_fname"]):
            remove(group_input["unsaved_steps_fname"])
        _logger.info(
            "Region %d: %d of %d samples of its local chain are now outside "
            "of it, starting the chain afresh.",
            region,
            outside,
            len(samples),
        )
