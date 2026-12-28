"""
Local chains for small groups of walkers (step 3 of TEC-142).

A small group whose walkers do not barely move (see postprocess.py) gets a
chain of its own, with stretch moves only, started from its walkers'
positions and confined to its region by the region rule (TEC-142,
2026-12-02). Once converged, the local chain's samples follow the posterior
restricted to the region, for bridge sampling, which sets the region's
weight. Local chains are saved and resumed: reaching the step limit only
pauses one (the group, and so the target, stay unresolved), since slow
convergence says nothing about the region's mass. The leak test and the
merging of small regions are kept but no longer used (`find_leak()`,
`merge_small_regions()`).
"""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha1
from os import makedirs, path
import logging

from emcee import EnsembleSampler, walkers_independent
from emcee.moves import StretchMove
import git.repo
import h5py
import numpy
from scipy.sparse.csgraph import connected_components

from group_convergence import get_quantities, test_group
from hacked_emcee_hdf5_backend import HDFBackend
from walker_distances import whiten

_logger = logging.getLogger(__name__)
_git_hash = str(
    git.repo.Repo(path.dirname(path.dirname(path.abspath(__file__)))).commit()
)

# The HDF5 group of the post-processing file holding the local chains, each in
# a group of its own (with its verdict and provenance).
_chains_group = "local_chains"
# The longest name of a local chain's buffer file before it is replaced by a
# hash: well under the 255 bytes most file systems allow, since the buffer's
# temporary replacements add a suffix (".XXXXXXXX.tmp"); HDF5 group names have
# no such limit.
_max_fname_length = 200


def check_likelihood(log_likelihood, positions, log_prob, pool, num_checks=5):
    """
    Raise if the likelihood does not reproduce stored log-probabilities.

    Args:
        log_likelihood:    The function the main chain sampled (see
            `MainChain.log_probability`).

        positions(array):    Positions from the main chain, one per row.

        log_prob(array):    The log-probabilities the main chain stored for
            them.

        pool:    Evaluates the likelihood in parallel.
    """

    indices = numpy.linspace(
        0, len(positions) - 1, min(num_checks, len(positions))
    ).astype(int)
    computed = numpy.array(
        [entry[0] for entry in pool.map(log_likelihood, positions[indices])]
    )
    if not numpy.allclose(computed, log_prob[indices], rtol=1e-8, atol=1e-8):
        raise RuntimeError(
            f"The likelihood gives {computed!r} where the main chain stored "
            f"{log_prob[indices]!r}: a different likelihood (code, cache "
            "rows or isochrone interpolation)."
        )


class ConfinedLogProbability:
    """
    The posterior restricted to one region, for emcee's vectorized mode.

    emcee calls it with all the proposals of a step at once, in the main
    process, so the region rule (with its nearest-sample searches) is never
    sent to the workers. Only the proposals in the region are evaluated, in
    the pool; the others get -inf, so they are rejected and the chain
    samples the posterior restricted to the region.
    """

    def __init__(self, log_probability, in_region, num_parameters, pool):
        """
        Set up the restricted posterior.

        Args:
            log_probability:    The function the main chain sampled (see
                `MainChain.log_probability`): called with one position,
                returns the log-probability followed by the blobs.

            in_region:    Called with points (one per row), returns whether
                each is in the region.

            num_parameters(int):    The number of sampled parameters. The
                position with all of them 0 is evaluated once, only to count
                the blobs: those of a rejected proposal are never stored, so
                NaN is enough.

            pool:    Evaluates ``log_probability`` in parallel (``map()``).
        """

        self._log_probability = log_probability
        self._in_region = in_region
        self._pool = pool
        self._outside = (-numpy.inf,) + (numpy.nan,) * (
            len(log_probability(numpy.zeros(num_parameters))) - 1
        )
        self._num_proposals = 0
        self._num_outside = 0

    def __call__(self, positions):
        """Return the log-probability and blobs of each position (a list)."""

        positions = numpy.asarray(positions)
        results = [self._outside] * len(positions)
        inside = numpy.flatnonzero(self._in_region(positions))
        for index, result in zip(
            inside, self._pool.map(self._log_probability, positions[inside])
        ):
            results[index] = tuple(result)
        self._num_proposals += len(positions)
        self._num_outside += len(positions) - inside.size
        return results

    def get_outside_fraction(self):
        """
        Return the fraction of the points evaluated so far outside the region.

        These are mostly proposals: how often the walkers are stopped by the
        region's boundary. A large fraction means the region's boundary
        matters to the chain (a separate region would rarely propose moves
        across it).
        """

        return self._num_outside / max(self._num_proposals, 1)


def get_starting_walkers(positions, num_walkers, rng, jitter=0.1):
    """
    Return starting walkers drawn from a group's distinct positions.

    If the group has fewer distinct positions than walkers, positions are
    reused with Gaussian jitter of ``jitter`` times their spread in each
    parameter.

    Args:
        positions(array):    The group's positions, one per row.

        num_walkers(int):    How many walkers to start.

        rng(numpy.random.Generator):    Chooses the positions and jitter.

    Returns:
        array:    The starting walkers, one per row.
    """

    distinct = numpy.unique(positions, axis=0)
    if len(distinct) >= num_walkers:
        walkers = distinct[
            rng.choice(len(distinct), num_walkers, replace=False)
        ]
    else:
        scale = distinct.std(axis=0)
        if (scale == 0).any():
            raise RuntimeError(
                f"Only {len(distinct)} distinct positions, not varying in "
                "every parameter: cannot start a local chain from them."
            )
        walkers = distinct[
            rng.choice(len(distinct), num_walkers)
        ] + jitter * scale * rng.standard_normal(
            (num_walkers, distinct.shape[1])
        )
    if not walkers_independent(walkers):
        raise RuntimeError(
            "The starting walkers of the local chain are not linearly "
            "independent."
        )
    return walkers


def get_typical_region(group_positions, percentile):
    """
    Return how to tell whether positions are typical of a group.

    A position is typical if its squared distance from the group's mean, in
    coordinates whitened by the group's own covariance (`whiten()`), is
    within the ``percentile`` of the group's own positions. Whitening by
    the group's own covariance keeps the separation from other groups at
    its true size (whitening several groups together compresses it), and a
    high percentile ignores the group's few stray positions. It treats the
    group as one roughly elliptical region, which holds in the latent
    coordinates (e.g. eccentricity and argument of periapsis are straight
    there).

    Args:
        group_positions(array):    The group's positions, one per row.

        percentile(float):    The percentile (0-100) of the group's own
            squared distances that bounds the typical region.

    Returns:
        (callable, float):
            Transforms positions (one per row) to the group's whitened
            coordinates, and the largest typical squared distance there.
    """

    transform = whiten(group_positions)
    return transform, numpy.percentile(
        numpy.sum(transform(group_positions) ** 2, axis=1), percentile
    )


def find_leak(local_positions, typical_regions):
    """
    Return the large group a local chain leaked into, if any.

    Entering another group's typical region even once means the regions
    connect.

    Args:
        local_positions(array):    Positions of the local chain, shape
            (steps, walkers, parameters).

        typical_regions(dict):    The typical region of each large group,
            indexed by group (see `get_typical_region()`).

    Returns:
        int or None:    The first large group (in index order) one of the
            positions is typical of, or None.
    """

    points = local_positions.reshape(-1, local_positions.shape[-1])
    for group, (transform, threshold) in typical_regions.items():
        if (numpy.sum(transform(points) ** 2, axis=1) <= threshold).any():
            return group
    return None


def start_local_chain(group, log_likelihood, rng, config, extend=False):
    """
    Return the backend of a group's local chain and its starting walkers.

    A new local chain records its provenance (see `run_local_chain()`). An
    existing one is resumed (starting walkers None), unless it already has a
    final verdict, which is returned instead of the starting walkers; with
    ``extend``, a converged chain is resumed too (a chain declared converged
    by hand never is).

    Args:
        group(dict):    See `run_local_chain()`.

        log_likelihood:    The function the main chain sampled (see
            `MainChain.log_probability`).

        rng(numpy.random.Generator):    Chooses the starting walkers.

        config:    The command line configuration.

        extend(bool):    Whether to resume a converged chain.

    Returns:
        (HDFBackend, array or None or str):
            The local chain's backend and its starting walkers, None to
            resume, or the existing final verdict.
    """

    makedirs(path.dirname(group["fname"]) or ".", exist_ok=True)
    backend = get_backend(group)
    if backend.initialized and backend.iteration > 0:
        with h5py.File(group["fname"], "r") as local_file:
            verdict = local_file[group["chain_name"]].attrs["verdict"]
        _logger.info(
            "Local chain %s has %d steps: %s.",
            repr(group["chain_name"]),
            backend.iteration,
            verdict,
        )
        resume = verdict == "unresolved" or (extend and verdict == "converged")
        return backend, (None if resume else verdict)
    walkers = get_starting_walkers(
        group["positions"], config.local_chain_walkers, rng
    )
    backend.reset(*walkers.shape)
    with h5py.File(group["fname"], "a") as local_file:
        chain_group = local_file[group["chain_name"]]
        chain_group.attrs["TICID"] = config.tic_id
        chain_group.attrs["GitHash"] = _git_hash
        chain_group.attrs["IsochroneInterpolation"] = (
            log_likelihood.isochrone_interpolation
        )
        chain_group.attrs["Walkers"] = group["walkers"]
        chain_group.attrs["BurnIn"] = config.burn_in
        chain_group.attrs["verdict"] = "unresolved"
        chain_group.create_dataset("starting_positions", data=walkers)
    return backend, walkers


def run_local_chain(group, in_region, log_likelihood, config, extend=False):
    """
    Run or resume one group's local chain, confined to its region.

    Runs blocks of ``config.local_chain_block`` steps until all quantiles of
    all quantities converge after some start discard, by the same test as
    for the large groups (`group_convergence.test_group()`, with all the
    chain's walkers in the region): "converged", the steps after the discard
    (stored with the chain) are samples of the posterior restricted to the
    region. Or until ``config.local_chain_max_steps`` steps were added in
    this call ("unresolved": resumed next time). A chain declared converged
    by hand needs a discard set too. The chain is confined to the region
    (`ConfinedLogProbability`), so it cannot leak; the fraction of points it
    evaluated outside the region is recorded with it, as a diagnostic of how
    much the boundary matters. So is whether its log-probability quantiles
    converged, which decides whether an unresolved chain's region weight can
    be trusted (see `get_local_chain_state()`).

    Args:
        group(dict):    The group: its walkers ("walkers"), their positions
            in it ("positions", one per row) and the stored log-probabilities
            there ("log_prob"), and where its local chain is: the
            post-processing file ("fname"), the chain's HDF5 group in it
            ("chain_name") and the buffer of its unwritten steps
            ("unsaved_steps_fname").

        in_region:    Called with points (one per row), returns whether each
            is in the group's region.

        log_likelihood:    The function the main chain sampled (see
            `MainChain.log_probability`).

        config:    The command line configuration.

        extend(bool):    Whether this is an automatic extension (TEC-142
            comment of 2026-12-03 on the extensions): a converged chain is
            resumed too, and every block of this call is run, more samples
            being the point; the verdict is then that of the last block's
            test.

    Returns:
        str:    The verdict.
    """

    rng = numpy.random.default_rng(config.seed)
    with ProcessPoolExecutor(
        max_workers=config.num_parallel,
        max_tasks_per_child=config.worker_max_tasks,
    ) as pool:
        check_likelihood(
            log_likelihood, group["positions"], group["log_prob"], pool
        )
        backend, state = start_local_chain(
            group, log_likelihood, rng, config, extend
        )
        if isinstance(state, str):
            return state
        confined = ConfinedLogProbability(
            log_likelihood, in_region, backend.shape[1], pool
        )
        sampler = EnsembleSampler(
            *backend.shape,
            confined,
            backend=backend,
            vectorize=True,
            moves=StretchMove(),
        )
        verdict = "unresolved"
        for _ in range(
            config.local_chain_max_steps // config.local_chain_block
        ):
            sampler.run_mcmc(state, config.local_chain_block)
            state = None
            # The same test as for the large groups, all walkers in the region.
            convergence = test_group(
                numpy.ones(backend.get_log_prob().shape, dtype=bool),
                get_quantities(backend.get_blobs(), backend.get_log_prob()),
                config.convergence_quantiles,
            )
            _logger.info(
                "Local chain %s: %d steps, %d of %d quantiles converged after "
                "discarding %d steps, %.3f of the points evaluated outside the "
                "region.",
                repr(group["chain_name"]),
                backend.iteration,
                sum(test.mixing.mixed for test in convergence.tests),
                len(convergence.tests),
                convergence.discard,
                confined.get_outside_fraction(),
            )
            verdict = (
                "converged"
                if all(test.mixing.mixed for test in convergence.tests)
                else "unresolved"
            )
            if verdict == "converged" and not extend:
                break
        # Steps since the last periodic flush are still in the buffer: save
        # them, so the file holds the whole chain the verdict is for (the
        # release reads only the file).
        backend.flush()
    with h5py.File(group["fname"], "a") as local_file:
        chain_group = local_file[group["chain_name"]]
        chain_group.attrs["verdict"] = verdict
        chain_group.attrs["discard"] = convergence.discard
        chain_group.attrs["outside_fraction"] = confined.get_outside_fraction()
        # Whether an unresolved chain's weight can be trusted at all (TEC-142
        # comment of 2026-12-03 on unconverged local chains).
        chain_group.attrs["log_prob_converged"] = all(
            test.mixing.mixed
            for test in convergence.tests
            if test.quantity == "log_prob"
        )
    return verdict


def get_group_input(in_group, positions, log_prob, config):
    """
    Return what `run_local_chain()` needs to know about one small group.

    Args:
        in_group(array):    Which positions are in the group, shape (steps,
            walkers).

        positions(array):    The main chain's positions after the burn-in
            (thinned), shape (steps, walkers, parameters).

        log_prob(array):    Their stored log-probabilities, shape (steps,
            walkers).

        config:    The command line configuration.

    Returns:
        dict:    See `run_local_chain()`.
    """

    walkers = numpy.flatnonzero(in_group.any(axis=0)).tolist()
    fname = config.postprocess_fname_pattern.format(tic_id=config.tic_id)
    # Grouping is deterministic, so the same walkers (all ever in the group)
    # give the same name on a rerun, and the chain is resumed.
    chain_name = "walkers" + "-".join(str(walker) for walker in walkers)
    unsaved_steps_fname = (
        f"{path.splitext(fname)[0]}.{_chains_group}.{chain_name}"
        ".unsaved_steps"
    )
    if len(path.basename(unsaved_steps_fname)) > _max_fname_length:
        unsaved_steps_fname = (
            f"{path.splitext(fname)[0]}.{_chains_group}.walkers"
            f"{sha1(chain_name.encode()).hexdigest()}.unsaved_steps"
        )
    return {
        "walkers": walkers,
        "positions": positions[in_group],
        "log_prob": log_prob[in_group],
        "fname": fname,
        "chain_name": f"{_chains_group}/{chain_name}",
        "unsaved_steps_fname": unsaved_steps_fname,
    }


def get_backend(group, read_only=False):
    """
    Return the backend of a group's local chain.

    Args:
        group(dict):    See `run_local_chain()`.

        read_only(bool):    Whether to open it read only.

    Returns:
        HDFBackend:    The backend.
    """

    return HDFBackend(
        group["fname"],
        name=group["chain_name"],
        read_only=read_only,
        unsaved_steps_fname=group["unsaved_steps_fname"],
    )


def get_local_chain_samples(group):
    """
    Return a group's local chain as the error budget takes a region's chain.

    Args:
        group(dict):    See `run_local_chain()`.

    Returns:
        (array, dict, int):    Whether each position is in the region (all of
        them: the chain is confined), the quantities at each position (see
        `group_convergence.get_quantities()`), and the discard stored with the
        chain.
    """

    local_chain = get_backend(group, read_only=True)
    with h5py.File(group["fname"], "r") as local_file:
        discard = int(local_file[group["chain_name"]].attrs["discard"])
    log_prob = local_chain.get_log_prob()
    return (
        numpy.ones(log_prob.shape, dtype=bool),
        get_quantities(local_chain.get_blobs(), log_prob),
        discard,
    )


def get_local_chain_state(group):
    """
    Return a group's local chain verdict, and whether its weight is reliable.

    An unresolved chain's region still gets a weight from the bridge, but if
    its log-probability quantiles have not converged it may still be climbing
    toward the region's bulk, so that weight may be badly underestimated
    (TEC-142 comment of 2026-12-03 on unconverged local chains).

    Args:
        group(dict):    See `run_local_chain()`.

    Returns:
        (str, bool):    The verdict (see `run_local_chain()`) and whether the
        log-probability quantiles converged (true for chains declared
        converged, and for converged chains stored before this was recorded).
    """

    with h5py.File(group["fname"], "r") as local_file:
        attributes = local_file[group["chain_name"]].attrs
        verdict = str(attributes["verdict"])
        return verdict, bool(
            attributes.get("log_prob_converged", verdict != "unresolved")
        )


def pool_samples(samples):
    """
    Return the samples of several regions as one region's.

    Args:
        samples([dict]):    Each region's samples: "positions", "log_prob",
            "walkers" and "steps", one row per sample.

    Returns:
        dict:    The same keys, concatenated, with the walkers of each region
            after the first renumbered past the previous ones.
    """

    offsets = numpy.cumsum(
        [0] + [region["walkers"].max() + 1 for region in samples[:-1]]
    )
    return {
        "positions": numpy.concatenate(
            [region["positions"] for region in samples]
        ),
        "log_prob": numpy.concatenate(
            [region["log_prob"] for region in samples]
        ),
        "steps": numpy.concatenate([region["steps"] for region in samples]),
        "walkers": numpy.concatenate(
            [
                region["walkers"] + offset
                for region, offset in zip(samples, offsets)
            ]
        ),
    }


def merge_small_regions(region_samples, labels, config):
    """
    Merge confirmed small regions whose local chains sample one basin.

    The leak test skips small groups (too few positions for a covariance),
    so two small regions that are one basin, with both local chains
    sampling the union, are not caught by it. Their local chains have many
    samples, so each region gets a typical region (`get_typical_region()`),
    and two regions connect if either one's samples are typical of the
    other. Connected sets (single linkage) become one region with the
    samples pooled.

    Args:
        region_samples(dict):    The samples of each confirmed small region,
            as returned by `resolve_small_groups()`.

        labels(array):    The group of each main-chain position.

        config:    The command line configuration (``leak_percentile``).

    Returns:
        (array, dict):
            The labels with each merged set relabelled to its lowest group,
            and the samples of each region after merging (walkers of a
            pooled region numbered consecutively, in group order).
    """

    groups = sorted(region_samples)
    typical_regions = {
        group: get_typical_region(
            region_samples[group]["positions"], config.leak_percentile
        )
        for group in groups
    }
    connected = numpy.eye(len(groups), dtype=bool)
    for first, first_group in enumerate(groups):
        for second, second_group in enumerate(groups):
            if first != second:
                connected[first, second] = (
                    find_leak(
                        region_samples[first_group]["positions"],
                        {second_group: typical_regions[second_group]},
                    )
                    is not None
                )
    which_set = connected_components(connected, directed=False)[1]
    merged_labels = labels.copy()
    merged_samples = {}
    for set_index in range(which_set.max() + 1):
        members = [groups[i] for i in numpy.flatnonzero(which_set == set_index)]
        if len(members) > 1:
            _logger.info(
                "Small regions %s are one basin: merged into group %d.",
                members,
                members[0],
            )
        merged_labels[numpy.isin(labels, members)] = members[0]
        merged_samples[members[0]] = pool_samples(
            [region_samples[group] for group in members]
        )
    return merged_labels, merged_samples


def run_small_region(main_chain, grouping, region, config, extend=False):
    """
    Run or resume one small region's local chain, and return its samples.

    Args:
        main_chain(MainChain):    The main chain's window and the function
            it sampled.

        grouping((array, RegionRule)):    The group of each position of
            ``main_chain.positions``, shape (steps, walkers), and the rule
            assigning points to regions.

        region(int):    The small region (its group's label).

        config:    The command line configuration.

        extend(bool):    See `run_local_chain()`.

    Returns:
        (str, dict, int):
            The local chain's verdict; the region's samples, the chain's
            steps after its stored discard, in the form bridge sampling
            takes them (see `bridge_sampling.cross_fit_log_evidence()`): one
            row per sample of "positions", "log_prob", "walkers" and "steps"
            (the local chain's); and the chain's total number of steps.
    """

    labels, rule = grouping
    group_input = get_group_input(
        labels == region, main_chain.positions, main_chain.log_prob, config
    )
    verdict = run_local_chain(
        group_input,
        lambda points: rule.classify(points) == region,
        main_chain.log_probability,
        config,
        extend,
    )
    _logger.info(
        "Group %d (walkers %s): local chain %s.",
        region,
        group_input["walkers"],
        verdict,
    )
    local_chain = get_backend(group_input, read_only=True)
    with h5py.File(group_input["fname"], "r") as local_file:
        discard = int(local_file[group_input["chain_name"]].attrs["discard"])
    kept = local_chain.get_log_prob(discard=discard)
    return (
        verdict,
        {
            "positions": local_chain.get_chain(discard=discard).reshape(
                kept.size, -1
            ),
            "log_prob": kept.flatten(),
            "walkers": numpy.broadcast_to(
                numpy.arange(kept.shape[1]), kept.shape
            ).flatten(),
        },
        local_chain.iteration,
    )


def resolve_small_groups(main_chain, labels, rule, config):
    """
    Run the local chains of the small regions, each confined to its region.

    Each small region is bridged like every other region, so a local chain
    is needed only for samples of the posterior restricted to the region.
    Leaks are no longer tested and nothing is merged (`find_leak()` and
    `merge_small_regions()` are kept, unused): merging a small region into a
    large group would take its share from the main chain, which does not mix
    between them.

    A local chain still unresolved after this run's steps does not stop
    post-processing: its region is bridged with the samples it has, and
    counts at its worst in the error budget (TEC-142 comment of 2026-12-03 on
    unconverged local chains; see `get_local_chain_state()`). If that costs
    too much, the target fails the budget, and rerunning resumes its local
    chains; a local chain can also be declared converged by hand.

    Args:
        main_chain(MainChain):    The main chain's window and the function
            it sampled.

        labels(array):    The group of each position of
            ``main_chain.positions``, shape (steps, walkers).

        rule(RegionRule):    Assigns points to regions.

        config:    The command line configuration.

    Returns:
        (dict, dict):
            The verdict of each small region's local chain ("converged",
            "unresolved", or "declared converged" if set by hand); and for
            each, whatever its verdict, the samples of its region, its local
            chain's steps after the stored discard, in the form bridge
            sampling takes them (see
            `bridge_sampling.cross_fit_log_evidence()`): one row per sample
            of "positions", "log_prob", "walkers" and "steps" (the local
            chain's).
    """

    verdicts = {}
    region_samples = {}
    for group in rule.small_regions:
        verdicts[group], region_samples[group] = run_small_region(
            main_chain, (labels, rule), group, config
        )[:2]
    unresolved = sorted(
        group for group, verdict in verdicts.items() if verdict == "unresolved"
    )
    if unresolved:
        _logger.warning(
            "TIC %d: the local chains of groups %s are unresolved; their "
            "regions count at their worst in the error budget.",
            config.tic_id,
            unresolved,
        )
    return verdicts, region_samples
