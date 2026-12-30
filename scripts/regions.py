"""
The regions bridge sampling estimates the mass of (step 4 of TEC-142).

The posterior is split into regions, one per large group and one per small
group, and their masses are estimated separately, except those of small
regions dropped because they cannot matter (see `negligible_groups.py`).
Any partition gives the right total, provided one fixed rule assigns every
point to at most one region, whatever its source: draws from the reference
densities are classified by `RegionRule`, and so are the local chains'
proposals, which it confines to their regions. Main-chain positions need no
classification: by construction the rule puts each of them in the region of
its label.

The rule (TEC-142 comments of 2026-11-23, 2026-11-24 and 2026-12-02):

1.  A point whose nearest main-chain position, among a small region's and
    the large groups', in that small region's own whitening, is one of the
    small region's is in that region (ties between small regions decided
    in the average of their metrics). The small regions are defined by
    their main-chain positions, not their local chains' samples, so the
    rule exists before the local chains it confines.

2.  Otherwise the kept 1a splits are replayed in order, giving the point's
    1a leaf. A leaf holding one large region gives that region; one holding
    several gives the region of the nearest of their samples, in the
    average of their own whitenings; one holding none gives the owner of
    the nearest large-group sample, in the whitening of all the large
    groups' positions together.
"""

import logging

import numpy
from scipy.spatial import cKDTree

from split_boundary import in_second_half
from walker_distances import whiten
from walker_groups import is_large

_logger = logging.getLogger(__name__)


class RegionRule:  # pylint: disable=too-many-instance-attributes
    """
    Assign points to regions.

    Attributes:
        large_regions(list):    The large regions (group labels), sorted.

        small_regions(list):    The small regions that are neither dropped
            nor left without weights (group labels), sorted.

        dropped_regions(list):    The small regions dropped with
            `drop_small()`, sorted. The rule still assigns points to them.

        dropped_limit(float):    The most they can weigh together, relative
            to the heaviest large region (see `negligible_groups.py`).

        unweighed_regions(list):    The small regions left without weights,
            since the main chain needs more sampling first (see
            `extensions.weigh_large_regions()`), sorted. The rule still
            assigns points to them.

        leaf_regions(dict):    The large regions each 1a leaf holds, sorted.

        labels(array):    The region of each main-chain position, shape
            (steps, walkers): the labels the rule was built from, which it
            reproduces, after those `label_earlier()` adds.
    """

    def __init__(self, grouping, positions):
        """
        Prepare the rule for one target.

        Small regions are defined by their main-chain positions, not by their
        local chains' samples, so the rule exists before the local chains and
        confines them (see `local_chain.ConfinedLogProbability`).

        Args:
            grouping(dict):    The grouping of the main chain's positions:
                ``splits``, the record of the 1a splits tested (see
                `walker_groups.find_groups()`); ``coarse_labels``, the
                1a leaf of each position, shape (steps, walkers); ``labels``,
                the group of each position after 1b; ``large_groups`` and
                ``small_groups``, the labels of the large and of the small
                groups.

            positions(array):    The main chain's positions, shape (steps,
                walkers, parameters).
        """

        if len(grouping["large_groups"]) == 0:
            raise ValueError(
                "No large group: the main chain has no region it samples "
                "reliably, so there is nothing to assign the rest of the "
                "parameter space to."
            )
        self.large_regions = sorted(
            int(group) for group in grouping["large_groups"]
        )
        self.dropped_regions = []
        self.dropped_limit = 0.0
        self.unweighed_regions = []
        self.labels = grouping["labels"]
        self._splits = [split for split in grouping["splits"] if split["kept"]]
        in_large = numpy.isin(grouping["labels"], grouping["large_groups"])
        pairs = numpy.unique(
            numpy.stack(
                [
                    grouping["coarse_labels"][in_large],
                    grouping["labels"][in_large],
                ],
                axis=1,
            ),
            axis=0,
        )
        self.leaf_regions = {
            int(leaf): sorted(pairs[pairs[:, 0] == leaf, 1].tolist())
            for leaf in numpy.unique(grouping["coarse_labels"])
        }
        # The nearest-sample searches, by key: what each one searches until
        # it is first used, then the built search (see `_get_search()`).
        self._search_specs = {}
        self._searches = {}
        large_positions = positions[in_large]
        large_owners = grouping["labels"][in_large]
        # Each small region's main-chain positions and whitening; searches for
        # ties between small regions are registered when first needed.
        self._small_regions = {}
        for region in grouping["small_groups"]:
            region_positions = positions[grouping["labels"] == region]
            self._small_regions[int(region)] = (
                region_positions,
                whiten(region_positions),
            )
        for region, (samples, transform) in self._small_regions.items():
            self._search_specs["own", region] = (
                samples,
                numpy.full(samples.shape[0], region),
                transform,
            )
            self._search_specs["large", region] = (
                large_positions,
                large_owners,
                transform,
            )
        for leaf, regions in self.leaf_regions.items():
            if len(regions) > 1:
                in_leaf = grouping["coarse_labels"] == leaf
                # Whitening the regions together would shrink the gaps
                # between them; each region's own whitening keeps them.
                self._search_specs["leaf", leaf] = (
                    positions[in_leaf & in_large],
                    grouping["labels"][in_leaf & in_large],
                    self._average_metric(
                        [
                            whiten(
                                positions[
                                    in_leaf & (grouping["labels"] == region)
                                ]
                            )
                            for region in regions
                        ],
                        positions.shape[-1],
                    ),
                )
        self._search_specs["fallback"] = (
            large_positions,
            large_owners,
            whiten(large_positions),
        )

    @property
    def small_regions(self):
        """The small regions that get weights (group labels), sorted."""

        return sorted(
            set(self._small_regions)
            - set(self.dropped_regions)
            - set(self.unweighed_regions)
        )

    def drop_small(self, regions, limit):
        """
        Drop small regions: their mass is not estimated.

        They keep their part of the parameter space, so the boundaries of the
        other regions do not change.

        Args:
            regions([int]):    The regions to drop (group labels).

            limit(float):    See ``dropped_limit``.

        Raises:
            ValueError:    If one is not a small region.
        """

        unknown = set(regions) - set(self._small_regions)
        if unknown:
            raise ValueError(f"{sorted(unknown)} are not small regions.")
        self.dropped_regions = sorted(regions)
        self.dropped_limit = limit

    def get_leaves(self, points):
        """
        Return the 1a leaf of each point, by replaying the kept splits.

        Each kept split, in the order the splits were made, classifies the
        points currently in the group it split by the side of its boundary
        they are on (`split_boundary.in_second_half()`). For the main chain's
        positions this reproduces the 1a labels.

        Args:
            points(array):    The points, one per row.

        Returns:
            array:    The leaf of each point.
        """

        leaves = numpy.zeros(points.shape[0], dtype=int)
        for split in self._splits:
            selected = numpy.flatnonzero(leaves == split["group"])
            if selected.size == 0:
                continue
            in_second = in_second_half(split["classifier"], points[selected])
            leaves[selected[in_second]] = split["new_group"]
        return leaves

    def classify(self, points):
        """
        Return the region of each point.

        First the small regions claim the points nearest their main-chain
        positions (`_claim_small()`). The others go through the replayed 1a
        splits (`get_leaves()`): a leaf holding one large region gives that
        region; one holding several gives the owner of the nearest of their
        samples, in the average of their own whitenings (each fitted to the
        region's positions in the leaf); one holding none
        gives the owner of the nearest large-group sample, in the whitening
        of all the large groups' positions together.

        Args:
            points(array):    The points, one per row.

        Returns:
            array:    The region (group label) of each point.
        """

        regions = self._claim_small(points)
        rest = numpy.flatnonzero(regions < 0)
        regions[rest] = self.assign_large(points[rest])
        return regions

    def assign_large(self, points):
        """
        Return the large region of each point, ignoring the small regions.

        The second part of `classify()`: the replayed 1a splits give each
        point's leaf; a leaf holding one large region gives that region, one
        holding several the owner of the nearest of their samples, one
        holding none the owner of the nearest large-group sample.

        Args:
            points(array):    The points, one per row.

        Returns:
            array:    The large region (group label) of each point.
        """

        regions = numpy.empty(points.shape[0], dtype=int)
        leaves = self.get_leaves(points)
        for leaf in numpy.unique(leaves):
            here = leaves == leaf
            large = self.leaf_regions[int(leaf)]
            if len(large) == 1:
                regions[here] = large[0]
            else:
                regions[here] = self._find_nearest(
                    ("leaf", int(leaf)) if large else "fallback", points[here]
                )[1]
        return regions

    def label_earlier(self, positions):
        """
        Add the regions of the positions before those the rule was built from.

        Groups are found from the last part of the main chain, but the
        convergence of the large regions is tested, and their samples taken,
        from all of it.

        Args:
            positions(array):    The earlier positions of the main chain,
                shape (steps, walkers, parameters).
        """

        distinct, index = numpy.unique(
            positions.reshape(-1, positions.shape[-1]),
            axis=0,
            return_inverse=True,
        )
        self.labels = numpy.concatenate(
            [
                self.classify(distinct)[index].reshape(positions.shape[:2]),
                self.labels,
            ]
        )

    def _get_search(self, key):
        """
        Return the search with the given key, building it on first use.

        Only distinct samples are kept: a chain repeats a walker's position
        at every rejected step, repeats share an owner, and dropping them
        changes no nearest distance (at 6% acceptance it shrinks the tree
        about 14-fold).

        Args:
            key:    Names a search recorded in ``self._search_specs``
                (its samples, their owners, and the transform to the
                coordinates distances are measured in).

        Returns:
            (cKDTree, array, callable):
                The tree of the transformed distinct samples, their owners,
                and the transform.
        """

        if key not in self._searches:
            samples, owners, transform = self._search_specs.pop(key)
            distinct, index = numpy.unique(samples, axis=0, return_index=True)
            self._searches[key] = (
                cKDTree(transform(distinct)),
                numpy.asarray(owners)[index],
                transform,
            )
        return self._searches[key]

    def _claim_small(self, points):
        """
        Return the small region claiming each point, or -1.

        Region k claims a point if, in k's whitening, the point's nearest
        main-chain position (k's and the large groups') is one of k's.
        The large groups' samples are first searched approximately (the one
        found is at most twice as far as the nearest): if it is closer than
        k's nearest, k does not claim the point; if it is more than twice as
        far, k does. Only the points in between need an exact test. A point
        claimed by several small regions goes to the owner of the nearest of
        their samples in the average of their metrics.

        Args:
            points(array):    The points, one per row.

        Returns:
            array:    The claiming region of each point, -1 if none.
        """

        claimed = numpy.full(points.shape[0], -1)
        if not self._small_regions:
            return claimed
        regions = numpy.array(sorted(self._small_regions), dtype=int)
        claims = numpy.zeros((regions.size, points.shape[0]), dtype=bool)
        for row, region in enumerate(regions):
            own = self._find_nearest(("own", region), points)[0]
            large = self._find_nearest(("large", region), points, eps=1.0)[0]
            claims[row] = own < large / 2
            unsure = numpy.flatnonzero((own >= large / 2) & (own < large))
            claims[row, unsure] = ~self._has_closer(
                ("large", region), points[unsure], own[unsure]
            )
        num_claims = claims.sum(axis=0)
        single = num_claims == 1
        claimed[single] = regions[claims[:, single].argmax(axis=0)]
        for claimants in numpy.unique(claims[:, num_claims > 1], axis=1).T:
            tied = numpy.flatnonzero(
                (num_claims > 1) & (claims == claimants[:, None]).all(axis=0)
            )
            claimed[tied] = self._find_nearest(
                self._get_tie_key(tuple(regions[claimants].tolist())),
                points[tied],
            )[1]
        return claimed

    def _get_tie_key(self, regions):
        """
        Return the key of the search deciding ties between small regions.

        The search is registered the first time these regions tie: their
        samples, in the average of their metrics (`_average_metric()`).

        Args:
            regions(tuple):    The small regions that claim a point, sorted.

        Returns:
            tuple:    The search's key (see `_get_search()`).
        """

        key = ("tie",) + regions
        if key not in self._search_specs and key not in self._searches:
            samples = [self._small_regions[region][0] for region in regions]
            self._search_specs[key] = (
                numpy.concatenate(samples),
                numpy.repeat(regions, [len(part) for part in samples]),
                self._average_metric(
                    [self._small_regions[region][1] for region in regions],
                    samples[0].shape[1],
                ),
            )
        return key

    @staticmethod
    def _average_metric(transforms, num_parameters):
        """
        Return a transform whose squared distances average those of others.

        Each transform is linear plus an offset, so its squared distances
        are a quadratic form, with matrix L L^T for the transform's matrix
        L. The average of these forms is positive definite, and x -> x C for
        its Cholesky factor C (C C^T = the average) measures distances in
        the averaged metric with no more coordinates than parameters.

        Args:
            transforms([callable]):    Each maps positions (one per row) to
                its coordinates (e.g. from `whiten()`).

            num_parameters(int):    The number of parameters (columns) of a
                position.

        Returns:
            callable:    The transform for the averaged metric.
        """

        matrices = [
            transform(numpy.eye(num_parameters))
            - transform(numpy.zeros((1, num_parameters)))
            for transform in transforms
        ]
        factor = numpy.linalg.cholesky(
            numpy.mean([matrix @ matrix.T for matrix in matrices], axis=0)
        )
        return lambda values: values @ factor

    def _find_nearest(self, key, points, eps=0.0):
        """
        Return each point's distance to its nearest sample, and its owner.

        Args:
            key:    The search (see `_get_search()`).

            points(array):    The points, one per row.

            eps(float):    If positive, the sample found may be up to
                1 + eps times farther than the nearest (``cKDTree.query()``),
                which is much faster in many dimensions.

        Returns:
            (array, array):    The distance to the sample found and its
                owner.
        """

        tree, owners, transform = self._get_search(key)
        distance, index = tree.query(transform(points), eps=eps, workers=-1)
        return distance, owners[index]

    def _has_closer(self, key, points, radii):
        """
        Return whether any sample is within the given distance of each point.

        Args:
            key:    The search (see `_get_search()`).

            points(array):    The points, one per row.

            radii(array):    The distance for each point.

        Returns:
            array:    For each point, whether a sample is at most its radius
                away.
        """

        tree, _, transform = self._get_search(key)
        return (
            tree.query_ball_point(
                transform(points), radii, return_length=True, workers=-1
            )
            > 0
        )


def _drop_excursions(rule, labels, dropped, positions):
    """
    Put excursion positions in small regions in no region.

    Excursions of walkers living elsewhere into a small region would make
    disconnected slivers of it, which can trap its confined local chain's
    walkers (TEC-161). A small region's main-chain positions only define its
    territory and seed its local chain, so the excursions are dropped from
    it: they get a group number in no region, and the rule divides their space
    by the other positions (TEC-161 comment of 2026-12-14 on dropping
    excursions).

    Args:
        rule(RegionRule):    The rule built from the old labels.

        labels(array):    The group of each main-chain position, shape
            (steps, walkers).

        dropped(array):    Which positions to drop (same shape).

        positions(array):    The main chain's positions, shape (steps,
            walkers, parameters).

    Returns:
        (array, dict):    The new labels, and for each large region, the
        dropped positions rule 2 would have given it (see
        `RegionRule.assign_large()`) as a fraction of its positions: their
        mass relative to the region's.
    """

    new_labels = labels.copy()
    new_labels[dropped] = labels.max() + 1
    for region, count in zip(
        *numpy.unique(labels[dropped], return_counts=True)
    ):
        _logger.info(
            "Region %d: %d excursion positions of walkers living elsewhere "
            "dropped (TEC-161).",
            region,
            count,
        )
        if not (new_labels == region).any():
            _logger.warning(
                "Region %d had only excursion positions: it is gone.", region
            )
    fractions = {}
    for region, count in zip(
        *numpy.unique(rule.assign_large(positions[dropped]), return_counts=True)
    ):
        fractions[int(region)] = count / (labels == region).sum()
        _logger.info(
            "%d of the dropped positions would otherwise belong to large "
            "region %d: %.3g of its positions.",
            count,
            region,
            fractions[int(region)],
        )
    return new_labels, fractions


def build_region_rule(main_chain, grouping, config):
    """
    Return the rule assigning points to bridge-sampling regions (step 4).

    Built before the local chains, which it confines to their regions, from
    the part of the main chain the groups were found from (its last steps).

    Args:
        main_chain(MainChain):    The main chain.

        grouping(dict):    ``splits``, ``coarse_labels`` and ``excursions``
            from `walker_groups.find_groups()`, and ``labels`` (the group of
            each position after 1b), for the last steps of the main chain.

        config:    The command line configuration
            (``group_min_large_walkers``).

    Returns:
        (RegionRule, dict):    The rule, and the dropped excursions' share of
        each large region's positions (see `_drop_excursions()`). The rule's
        ``labels`` are the region of each main-chain position: its group,
        except that excursions in small regions are in no region. The rule
        assigns the positions before those grouped. Everything
        after the rule uses these labels; how each region was found is still
        told by the grouping's own (TEC-161 comments of 2026-12-14).
    """

    labels = grouping["labels"]
    positions = main_chain.positions[-labels.shape[0] :]
    large_groups = []
    small_groups = []
    for group in numpy.unique(labels):
        if is_large(labels == group, config.group_min_large_walkers):
            large_groups.append(int(group))
        else:
            small_groups.append(int(group))

    def make_rule():
        """Return the rule for the current labels and small groups."""

        return RegionRule(
            {
                "splits": grouping["splits"],
                "coarse_labels": grouping["coarse_labels"],
                "labels": labels,
                "large_groups": large_groups,
                "small_groups": small_groups,
            },
            positions,
        )

    rule = make_rule()
    dropped = grouping["excursions"] & numpy.isin(labels, small_groups)
    dropped_fractions = {}
    if dropped.any():
        labels, dropped_fractions = _drop_excursions(
            rule, labels, dropped, positions
        )
        small_groups = [
            group for group in small_groups if (labels == group).any()
        ]
        rule = make_rule()
    for region in large_groups:
        here = labels == region
        _logger.info(
            "Region %d (large): %.3f of positions, %d walkers ever, in 1a "
            "leaves %s.",
            region,
            here.mean(),
            here.any(axis=0).sum(),
            [
                leaf
                for leaf, regions in rule.leaf_regions.items()
                if region in regions
            ],
        )
    for region in small_groups:
        here = labels == region
        _logger.info(
            "Region %d (small): %.4f of positions, %d walkers ever.",
            region,
            here.mean(),
            here.any(axis=0).sum(),
        )
    if labels.shape[0] < main_chain.positions.shape[0]:
        rule.label_earlier(main_chain.positions[: -labels.shape[0]])
    return rule, dropped_fractions


def check_dropped_mass(dropped_fractions, masses, reason, config):
    """
    Return why the run stops, a review if dropped excursions weigh too much.

    Excursions into small regions are dropped (see `build_region_rule()`).
    Those that would otherwise belong to a large region r are about f_r w_r
    of the posterior: their share f_r of r's positions times r's weight.
    Nothing bounds it, so if it is above ``config.max_dropped_mass`` for any
    large region, the run stops for a review, with its results saved (the
    local chains ran anyway, so the target can still be declared converged
    if the dropped part is judged unphysical; TEC-161 comment of 2026-12-14
    on the dropped mass).

    Args:
        dropped_fractions(dict):    f_r of each large region with dropped
            positions.

        masses(dict):    The mass of each region (see
            `extensions.finish_target()`), with its ``weight``.

        reason(str):    Why the automatic extensions stopped.

        config:    The command line configuration (``max_dropped_mass``).

    Returns:
        str:    ``reason``, or with the review of the dropped mass added (in
        place of "converged").
    """

    reviews = []
    for region, fraction in sorted(dropped_fractions.items()):
        dropped_mass = fraction * masses[region].weight
        _logger.info(
            "Dropped excursions that would otherwise belong to region %d: "
            "%.3g of the posterior (limit %g).",
            region,
            dropped_mass,
            config.max_dropped_mass,
        )
        if dropped_mass > config.max_dropped_mass:
            reviews.append(
                f"review: dropped excursions are {100 * dropped_mass:.2g}% of "
                f"the posterior in region {region}"
            )
    if not reviews:
        return reason
    return "; ".join(reviews if reason == "converged" else [reason] + reviews)
