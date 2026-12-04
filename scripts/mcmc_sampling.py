#!/usr/bin/env python3

"""Use EMCEE to sample a TESS eclipsing binary."""

from os import path, makedirs
import logging
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Process, Queue
from itertools import count
from traceback import format_exc

from configargparse import ArgumentParser, DefaultsFormatter
from emcee import EnsembleSampler, walkers_independent
from emcee.moves import DEMove, StretchMove, MHMove
import h5py
import numpy
import git.repo

from general_purpose_python_modules.multiprocessing_util import (
    setup_process,
    setup_process_map,
)
from general_purpose_python_modules.emcee_util import (
    save_initial_position,
    load_initial_positions,
)

from sqlalchemy import select, update
from bui.db_interface import Session
from bui.select_ticids.data_model import JobGroup, get_ticid_select_tables
from utils import lmfit_and_tweak, params_to_sample, FamilyMixtureProposal
from initial_walkers import load_proposals
from hacked_emcee_hdf5_backend import HDFBackend, CorruptSamplesError
from log_likelihood import SampleParams, LogLikelihood
from binary_parameters import BinaryParams
from log_likelihood_priors import LogLikelihoodPriorsOnly
from chain_segments import archive_segments, get_latest_last_step
from mode_hops import default_mode_hops, get_mode_hops
from paths import results_dir, samples as samples_fname_pattern
from find_starting_positions import (
    FindStartingPositions,
    add_scenario_grid_arguments,
)

_logger = logging.getLogger(__name__)
_git_hash = str(
    git.repo.Repo(path.dirname(path.dirname(path.abspath(__file__)))).commit()
)

default_logging_format = (
    "%(levelname)s %(asctime)s %(name)s: %(message)s | "
    "%(pathname)s.%(funcName)s:%(lineno)d"
)


def get_isochrone_interpolation(samples_fname=None):
    """
    Return the isochrone interpolation of a likelihood for a samples file.

    Args:
        samples_fname(str or None):    The samples file the likelihood is for,
            or None if there is none (e.g. a new preparation).

    Returns:
        str:    The file's IsochroneInterpolation attribute; "linear" if the
            file has none (it predates the setting); the current default
            (`BinaryParams.default_isochrone_interpolation`) without a file.
    """

    if samples_fname is None:
        return BinaryParams.default_isochrone_interpolation
    with h5py.File(samples_fname, "r") as samples_file:
        method = samples_file.attrs.get("IsochroneInterpolation", "linear")
    return method.decode() if isinstance(method, bytes) else method


def parse_command_line():
    """Return the command line configuration."""

    parser = ArgumentParser(
        description=__doc__,
        default_config_files=["mcmc_sampling.cfg"],
        args_for_writing_out_config_file=["--generate-config-file"],
        args_for_setting_config_path=["--config-file", "-c"],
        formatter_class=DefaultsFormatter,
        ignore_unknown_config_file_keys=False,
    )
    parser.add_argument(
        "tic_id", type=int, help="The TIC identifier to sample."
    )
    parser.add_argument(
        "--priors-only",
        action="store_true",
        help="If passed, the distribution sampled is just the priors.",
    )
    parser.add_argument(
        "--samples-fname-pattern",
        default=samples_fname_pattern,
        help="The filename where to save samples. If the file already exists, "
        "sampling continues, adding more points to the existing chain.",
    )
    parser.add_argument(
        "--num-random-walkers",
        type=int,
        default=0,
        help="Number of additional walkers to start at random positions in "
        "addition to those for which optimizing the starting point is "
        "attempted. The total number of walkers used is "
        "``--num-random-walkers`` + ``--initial-num-ages`` * "
        "``--initial-num-mehs`` * ``--initial-num-ws``.",
    )
    add_scenario_grid_arguments(parser)
    parser.add_argument(
        "--restart-steps",
        type=int,
        default=3000,
        help="To avoid samples being stuck in local minima which under the "
        "emcee algorithm may never be drained, every this many steps the "
        "sampling stars from scratch, initialized with the top distinct samples"
        " from all currently accumulated steps until all walkers end up within "
        "``--restart-log-likelihood-range`` of each other on the last of these "
        "steps. After this, normal sampling to converge proceeds.",
    )
    parser.add_argument(
        "--restart-log-likelihood-range",
        type=float,
        default=30,
        help="If the log-likelihood spread between most and least likely "
        "walker at the end of ``--restart-steps`` is less than this, the true "
        "sampling begins.",
    )
    parser.add_argument(
        "--force-restart",
        action="store_true",
        help="If passed, the current run will not be considered final.",
    )
    parser.add_argument(
        "--skip-restart-lstsq",
        action="store_true",
        help="If passed, the least-squares optimization step when finding "
        "restart samples is skipped.",
    )
    parser.add_argument(
        "--continue-status",
        type=int,
        default=4,
        help="The status assigned to the tics for which sampling should "
        "continue (default: sample).",
    )
    parser.add_argument(
        "--changed-likelihood-statuses",
        type=int,
        default=[5],
        nargs="+",
        help="The status(es) assigned to the tics for which likelihood has "
        "changed since the last sampling run (default: changed_likelihood). "
        "This will cause the sampling to restart from the last step of the "
        "existing chain, rather than continuing.",
    )

    parser.add_argument(
        "--num-parallel",
        type=int,
        default=16,
        help="The number of parallel processes to use.",
    )
    parser.add_argument(
        "--worker-max-tasks",
        type=int,
        default=25600,
        help="How many log-likelihood evaluations each worker process does "
        "before it is replaced by a fresh one (a safeguard against memory "
        "growth; none was seen over 4000 evaluations, 2026-11-19). The "
        "default is 100 steps of 256 walkers. Every worker writes its own log "
        "files, so a low value leaves many files.",
    )
    parser.add_argument(
        "--fname-datetime-format",
        default="%Y%m%d%H%M%S",
        help="How to format date and time as part of filenames (e.g. when "
        "creating output files for multiprocessing.",
    )
    parser.add_argument(
        "--std-out-err-fname",
        default=path.join(
            results_dir, "logs", "tess{tic_id:d}_{task}_{now!s}_{pid:d}.outerr"
        ),
        help="Filename to redirect worker process stdout and stderr to during "
        "multiprocessing. Should include at least `{pid:d}` (worker process "
        "id) substitution to avoid mangling, but may also include `{tic_id:d}`"
        " and `{now}` (approximate date and time the process started).",
    )
    parser.add_argument(
        "--logging-fname",
        default=path.join(
            results_dir, "logs", "tess{tic_id:d}_{task}_{now!s}_{pid:d}.log"
        ),
        help="Filename for log mesasges from sampling. See "
        "``--std-out-err-fname`` for possible substitutions.",
    )
    parser.add_argument(
        "--logging-verbosity",
        "--verbosity",
        choices=["debug", "info", "warning", "error", "critical"],
        default="info",
        help="The lowest importance level of logging messages to issue.",
    )
    parser.add_argument(
        "--logging-datetime-format",
        default=None,
        help="How to format date and time as part of filenames (e.g. when "
        "creating output files for multiprocessing.",
    )
    parser.add_argument(
        "--logging-message-format",
        "--logging-format",
        "--log-fmt",
        default=default_logging_format,
        help="How to format logging messages. See python logging module "
        "documentation for details.",
    )
    parser.add_argument(
        "--starting-positions-only",
        action="store_true",
        help="If passed, no sampling is performed. Instead a samples files is "
        "created containing only the starting walker positions.",
    )
    parser.add_argument(
        "--overwrite-cache",
        nargs="+",
        default=[],
        type=str.upper,
        choices=["BLS", "SED"],
        help="If passed, the specified cache will be re-computed and "
        "overwritten.",
    )
    parser.add_argument(
        "--ignore-git-hash",
        action="store_true",
        help="If specified the current git hash is not checked against what is "
        "in the file.",
    )
    parser.add_argument(
        "--update-git-hash",
        action="store_true",
        help="If specified the current git hash relpaces what is in the file.",
    )
    parser.add_argument(
        "--max-mcmc-steps",
        type=int,
        default=None,
        help="The maximum number of steps the MCMC sampler is allowed to add, "
        "instead of stopping at the next restart point (see "
        "--restart-steps). Unless the run is final, a restart still follows.",
    )
    parser.add_argument(
        "--mode-hop-fraction",
        type=float,
        default=None,
        help="Fraction of steps that use the ``--mode-hop-move`` instead of "
        "the stretch move, to let walkers jump between separated solutions "
        "(e.g. young and old) in proportion to their posterior mass. Each "
        "chain segment records it (see `get_mode_hops()`): unless given, a "
        "resumed segment keeps its own, a segment after a restart takes the "
        "previous one's, and a new chain takes "
        f"{default_mode_hops['fraction']:g}; given and different from a "
        "resumed segment's, it is an error.",
    )
    parser.add_argument(
        "--mode-hop-move",
        choices=["family-mixture", "differential-evolution"],
        default=None,
        help="The move used for the ``--mode-hop-fraction`` of steps, "
        "recorded like it (a new chain takes "
        f"{default_mode_hops['move']}). "
        "``family-mixture`` proposes each walker independently from an equal "
        "weight mixture of the family proposals saved by initial_walkers.py "
        "in the samples file (Metropolis-Hastings with the proposal density "
        "ratio), so jumps do not need the solutions to have similar shapes; "
        "samples files prepared without proposals are refused. "
        "``differential-evolution`` moves each walker by the full difference "
        "between two other walkers (gamma = 1, ter Braak 2006), which rarely "
        "crosses between solutions of different shapes in many dimensions "
        "(TEC-119).",
    )
    parser.add_argument(
        "--initial-state-from",
        default=None,
        help="A samples file from a previous run (keep it outside the results "
        "directory so names do not clash). If the samples file for this run "
        "has no chain yet, the walkers start from the last step of this "
        "file's ``mcmc`` chain instead of searching for starting positions. "
        "The physical parameters stored in the blobs are used, so the file "
        "may come from an older parametrization.",
    )

    return parser.parse_args()


def detect_likelihood_change(tic_id, config):
    """Return True if the likelihood changed for tic_id, False to continue.

    Looks up tic_id in the BUI job-group tables and compares its status
    to --continue-status and --changed-likelihood-statuses.  Raises
    ValueError if the TIC is not found or its status matches neither.
    """

    status = None
    matched_job_group = None
    with Session.begin() as db_session:  # pylint: disable=no-member
        job_groups = db_session.execute(select(JobGroup)).scalars().all()
        for job_group in job_groups:
            SelectTable = get_ticid_select_tables(
                job_group.select_tic_table, must_exist=True
            )[0]
            tic_entry = db_session.execute(
                select(SelectTable).filter_by(id=tic_id, job_group=job_group.id)
            ).scalar_one_or_none()
            if tic_entry is None:
                continue
            assert status is None, f"TIC {tic_id} found in multiple job groups!"
            status = tic_entry.status
            matched_job_group = job_group

        if status is None:
            raise ValueError(f"TIC {tic_id} not found in any job group table.")
        if status == config.continue_status:
            return False, matched_job_group.select_tic_table
        if status in config.changed_likelihood_statuses:
            return True, matched_job_group.select_tic_table
        raise ValueError(
            f"TIC {tic_id} has status {status} in table "
            f"{matched_job_group.select_tic_table!r} "
            f"(job group {matched_job_group.id})"
            f", which is neither the continue status "
            f"({config.continue_status}) nor one of the "
            f"changed-likelihood statuses "
            f"({config.changed_likelihood_statuses})."
        )


def get_backend(samples_fname, config):
    """Return properly configured EMCEE backend to store generated samples."""

    samples_dir = path.dirname(samples_fname)
    try:
        makedirs(samples_dir)
    except FileExistsError:
        if not path.isdir(samples_dir):
            raise

    backend = HDFBackend(samples_fname)
    reset = True
    if path.exists(samples_fname):
        print("Found existing samples file:", samples_fname)
        with h5py.File(
            samples_fname, "r+" if config.update_git_hash else "r"
        ) as samples_file:
            if config.update_git_hash:
                samples_file.attrs["GitHash"] = _git_hash
            assert (
                config.ignore_git_hash
                or samples_file.attrs["GitHash"] == _git_hash
            ), f"Git commit hash changed since {samples_fname!r} was created"
            if "mcmc" in samples_file:
                reset = False
        if not reset:
            _logger.info(
                "Existing chain with %d samples found for TIC ID: %d. "
                "Extending.",
                backend.iteration,
                config.tic_id,
            )
    if reset:
        backend.reset(
            config.num_random_walkers
            + config.initial_num_ages
            * config.initial_num_mehs
            * config.initial_num_ws,
            len(SampleParams._fields),
        )
        with h5py.File(samples_fname, "a") as samples_file:
            samples_file.attrs["TICID"] = config.tic_id
            samples_file.attrs["GitHash"] = _git_hash
            # A new chain without prepared walkers: the current default, as
            # for any likelihood without a samples file.
            samples_file.attrs["IsochroneInterpolation"] = (
                get_isochrone_interpolation()
            )
        _logger.info(
            "Starting new chain for TIC ID: %d.",
            config.tic_id,
        )

    with h5py.File(samples_fname, "r") as samples_file:
        return backend, samples_file["mcmc"].attrs.get("final_run", False)


def get_all_samples(backend):
    """Return merged current and prelim samples and log-prob from backend."""

    if backend.iteration > 0:
        log_prob = backend.get_log_prob()
        samples = backend.get_chain()
    with h5py.File(backend.filename, "r") as samples_f:
        for prelim in count():
            chain_name = f"prelim_mcmc_{prelim}"
            if chain_name in samples_f:
                prelim_backend = HDFBackend(
                    backend.filename, name=chain_name, read_only=True
                )
                if prelim_backend.iteration > 0:
                    if prelim == 0 and backend.iteration == 0:
                        log_prob = prelim_backend.get_log_prob()
                        samples = prelim_backend.get_chain()
                    else:
                        log_prob = numpy.concatenate(
                            (log_prob, prelim_backend.get_log_prob())
                        )
                        samples = numpy.concatenate(
                            (samples, prelim_backend.get_chain())
                        )
            else:
                break
    return log_prob, samples


def prepare_restart(backend):
    """Prepare to restart sampling and return independent samples & log-prob."""

    if backend.iteration == 0:
        with h5py.File(backend.filename, "r") as samples_f:
            if "seed_log_prob" in samples_f["mcmc"]:
                assert "seed_samples" in samples_f["mcmc"]
                result = (
                    samples_f["mcmc/seed_log_prob"][:],
                    samples_f["mcmc/seed_samples"][:],
                )
            else:
                result = (None, None)
        if result[0] is not None:
            assert result[1] is not None
            result += load_initial_positions(
                backend.filename,
                num_walkers=backend.shape[0],
                num_params=backend.shape[1],
                chain_name="mcmc",
                blobs_dtype=[("tweaked_log_prob", float)],
            )
            if len(result) == 4:
                return result[:3] + (None, None) + (result[3],)
            assert len(result) == 6
            return result

    log_prob, samples = get_all_samples(backend)

    # The shape and iteration properties read from the "mcmc" group, which is
    # renamed below. Capture everything that depends on it before the move.
    chain_shape = backend.shape
    num_walkers = chain_shape[0]
    restarting = backend.iteration > 0

    if restarting:
        with h5py.File(backend.filename, "r+") as samples_f:
            for prelim in count():
                chain_name = f"prelim_mcmc_{prelim}"
                if chain_name not in samples_f:
                    samples_f.move("mcmc", chain_name)
                    break

    _logger.info(
        "Restarting sampling. Last step log-likelihood spread: %s. Choosing top"
        "samples from %d.",
        repr(log_prob[-1].max() - log_prob[-1].min()),
        log_prob.size,
    )
    ordered_indices = numpy.unique(log_prob, return_index=True)[1]
    select_from = num_walkers

    if restarting:
        backend.reset(*chain_shape)
    while select_from <= ordered_indices.size:
        top_indices = numpy.random.choice(
            ordered_indices[-select_from:], num_walkers
        )
        _logger.debug(
            "Top indices (shape: %s): %s", top_indices.shape, top_indices
        )
        top_indices = numpy.unravel_index(top_indices, log_prob.shape)
        initial_state = samples[top_indices]
        if walkers_independent(initial_state):
            with h5py.File(backend.filename, "r+") as samples_f:
                samples_f["mcmc"].create_dataset(
                    "seed_log_prob", data=log_prob[top_indices]
                )
                samples_f["mcmc"].create_dataset(
                    "seed_samples", data=initial_state
                )
            return (
                log_prob[top_indices],
                initial_state,
                numpy.empty(chain_shape, dtype=float),
                numpy.empty(num_walkers, dtype=float),
                None,
                numpy.zeros(num_walkers, dtype=bool),
            )

    return (None, samples[0]) + 4 * (None,)


def find_restart_samples(input_queue, output_queue, log_likelihood, config):
    """Find a restart sample given one of the top samples of the old chain."""

    try:
        numpy.random.seed()
        setup_process(task="find_restart_samples", **vars(config))
        for input_ind, input_sample in iter(input_queue.get, "STOP"):
            if config.skip_restart_lstsq:
                output_queue.put(
                    (
                        input_ind,
                        input_sample,
                        input_sample,
                        numpy.nan,
                        numpy.nan,
                    )
                )
            else:
                _logger.info("Found suitable sample for index %d.", input_ind)
                output_queue.put(
                    (input_ind,) + lmfit_and_tweak(input_sample, log_likelihood)
                )

    except:  # pylint: disable=bare-except
        _logger.critical("Restart sample worker failed:\n%s", format_exc())
        output_queue.put(None)


def restart_sampling(
    backend, config, log_likelihood
):  # pylint: disable=too-many-locals
    """Prepare the next round of sampling."""

    (
        seed_log_prob,
        seed_samples,
        initial_state,
        _,
        _,
        positions_found,
    ) = prepare_restart(backend)
    if seed_log_prob is None:
        assert seed_samples is not None
        _logger.warning(
            "Failed to find a set of independent walkers. Continuing "
            "preliminary MCMC."
        )
        return backend, seed_samples, False

    if config.changed_likelihood:
        _logger.info(
            "Log-likelihood function changed since last sampling. "
            "Re-evaluating seed log-likelihoods."
        )
        with ProcessPoolExecutor(
            max_workers=config.num_parallel,
            initializer=setup_process_map,
            initargs=(vars(config),),
            max_tasks_per_child=config.worker_max_tasks,
        ) as pool:
            seed_log_prob = numpy.array(
                [e[0] for e in pool.map(log_likelihood, seed_samples)]
            )

    _logger.debug(
        "Spread in seed log probabilities: %s",
        repr(seed_log_prob.max() - seed_log_prob.min()),
    )

    needed_indices = numpy.flatnonzero(numpy.logical_not(positions_found))
    input_queue = Queue()
    for i in needed_indices:
        input_queue.put((i, seed_samples[i]))

    for _ in range(config.num_parallel):
        input_queue.put("STOP")

    output_queue = Queue()

    workers = [
        Process(
            target=find_restart_samples,
            args=(input_queue, output_queue, log_likelihood, config),
        )
        for _ in range(config.num_parallel)
    ]
    for process in workers:
        process.start()
    for _ in needed_indices:
        result = output_queue.get()
        if result is None:
            # pylint: disable=invalid-name
            for w in workers:
                w.terminate()
            # pylint: enable=invalid-name
            raise RuntimeError("Failed to find initial walker positions.")
        _logger.debug(
            "Proposed initial position %d:\n%s\n%s\n->\n%s\n%s\n->\n%s\n%s\n"
            "Log likelihood: %s (%s) -> %s -> %s. ",
            result[0],
            seed_samples[result[0]],
            log_likelihood.get_sample_params(seed_samples[result[0]]),
            result[1],
            log_likelihood.get_sample_params(result[1]),
            result[2],
            log_likelihood.get_sample_params(result[2]),
            seed_log_prob[result[0]],
            log_likelihood(seed_samples[result[0]])[0],
            result[3],
            result[4],
        )
        start_sample = (
            result[2]
            if result[4] > seed_log_prob[result[0]]
            else seed_samples[result[0]]
        )
        _logger.info(
            "Using %s sample for walker %d:\n%s",
            "tweaked" if result[4] > seed_log_prob[result[0]] else "original",
            result[0],
            start_sample,
        )
        save_initial_position(
            start_sample,
            backend.filename,
            nwalkers=backend.shape[0],
            index=result[0],
            log_prob_result=result[3:5],
        )
        initial_state[result[0]] = start_sample
    return (
        backend,
        initial_state,
        seed_log_prob.max() - seed_log_prob.min()
        < config.restart_log_likelihood_range,
    )


def get_previous_last_step(previous_fname, log_likelihood, config, num_walkers):
    """
    Return walkers from the last step of a previous samples file.

    The blobs (physical parameters) of the last step of the ``mcmc`` chain are
    converted to the current latent coordinates. The chain itself is not used
    because its latent coordinates may follow an older transform. The walkers
    are evaluated with the new log-likelihood: if their log-probability
    spread is already within ``config.restart_log_likelihood_range`` (and no
    restart is forced), sampling can go straight to the final run.

    Args:
        previous_fname(str):    The samples file of the previous run.

        log_likelihood(LogLikelihood):    The log-likelihood of the new run,
            defining the latent coordinates.

        config:    The command line configuration (TIC ID, parallelism and
            restart settings).

        num_walkers(int):    The number of walkers of the new run; must match
            the file.

    Returns:
        (array, bool):
            The initial state, shape (num_walkers, number of parameters), and
            whether to start the final run.
    """

    with h5py.File(previous_fname, "r") as previous_file:
        if previous_file.attrs["TICID"] != config.tic_id:
            raise ValueError(
                f"{previous_fname!r} is for TIC {previous_file.attrs['TICID']}"
                f", not {config.tic_id}."
            )
        chain = previous_file["mcmc"]
        num_steps = chain.attrs["iteration"]
        if num_steps == 0:
            raise ValueError(f"{previous_fname!r} has an empty mcmc chain.")
        last_blobs = chain["blobs"][num_steps - 1]
    if last_blobs.shape[0] != num_walkers:
        raise ValueError(
            f"{previous_fname!r} has {last_blobs.shape[0]} walkers, but this "
            f"run has {num_walkers}; adjust the walker configuration."
        )
    initial_state = numpy.array(
        [
            params_to_sample(SampleParams(*blob), log_likelihood)
            for blob in last_blobs
        ]
    )
    return initial_state, is_final_start(
        initial_state,
        log_likelihood,
        config,
        f"step {num_steps} of {previous_fname!r}",
    )


def is_final_start(initial_state, log_likelihood, config, source):
    """
    Return whether sampling from the given walkers can be the final run.

    It can if the log-probability spread of the walkers is already within
    ``config.restart_log_likelihood_range`` and no restart is forced.

    Args:
        initial_state(array):    The walkers, one latent sample per row.

        log_likelihood(LogLikelihood):    Evaluates the walkers.

        config:    The command line configuration (parallelism and restart
            settings).

        source(str):    Where the walkers came from, for the log message.
    """

    with ProcessPoolExecutor(
        max_workers=config.num_parallel,
        initializer=setup_process_map,
        initargs=(vars(config),),
        max_tasks_per_child=config.worker_max_tasks,
    ) as pool:
        initial_log_prob = numpy.array(
            [entry[0] for entry in pool.map(log_likelihood, initial_state)]
        )
    log_prob_spread = initial_log_prob.max() - initial_log_prob.min()
    final_run = (
        not config.force_restart
        and log_prob_spread < config.restart_log_likelihood_range
    )
    _logger.info(
        "Starting from %s. Log-probability spread of the walkers: %s, %s.",
        source,
        repr(log_prob_spread),
        "starting the final run" if final_run else "not final yet",
    )
    return final_run


def restart_after_likelihood_change(backend, config, log_likelihood, final_run):
    """
    Start the chain anew after the likelihood changed (TEC-154).

    The segments sampled with the old likelihood are moved into a new
    ``likelihood_<N>`` group (see `chain_segments.archive_segments()`), so
    later restarts do not rank their positions by stale log-probabilities,
    and the new chain starts from the last step of the most recent segment;
    emcee evaluates the new likelihood there itself. Only if those walkers
    are not independent does it restart as usual (ranking by the old
    log-probabilities, which only chooses starting points), archiving the old
    segments afterwards.

    Returns:
        (HDFBackend, array, bool):    The backend, the starting positions and
        whether this is the final run.
    """

    shape = backend.shape
    last_step = get_latest_last_step(backend.filename)
    if last_step is None or not walkers_independent(last_step):
        backend, initial_state, final_run = restart_sampling(
            backend, config, log_likelihood
        )
        archive = archive_segments(backend.filename, include_current=False)
    else:
        archive = archive_segments(backend.filename, include_current=True)
        backend.reset(*shape)
        initial_state = last_step
        for index, position in enumerate(initial_state):
            save_initial_position(
                position, backend.filename, nwalkers=shape[0], index=index
            )
    _logger.info(
        "Likelihood changed: segments %s moved into %s; starting from %s.",
        archive[1],
        archive[0],
        (
            "the last step of the latest one"
            if initial_state is last_step
            else "a restart ranked by the old log-probabilities"
        ),
    )
    return backend, initial_state, final_run


def check_log_likelihood_consistency(backend, log_likelihood, config):
    """Raise if recomputed log-likelihoods differ from those stored in file."""

    _logger.info("Verifying log-likelihood consistency with existing chain.")
    last_positions = backend.get_chain()[-1]
    stored_log_probs = backend.get_log_prob()[-1]
    with ProcessPoolExecutor(
        max_workers=config.num_parallel,
        initializer=setup_process_map,
        initargs=(vars(config),),
        max_tasks_per_child=config.worker_max_tasks,
    ) as pool:
        computed = numpy.array(
            [e[0] for e in pool.map(log_likelihood, last_positions)]
        )
    mismatches = numpy.logical_not(
        numpy.isclose(computed, stored_log_probs, rtol=1e-8, atol=1e-08)
    )
    if mismatches.any():
        raise RuntimeError(
            f"Log-likelihood mismatch for {mismatches.sum()} walker(s):\n"
            + "\n".join(
                f"  Walker {i}: computed {computed[i]}, "
                f"stored {stored_log_probs[i]}"
                for i in numpy.flatnonzero(mismatches)
            )
        )
    _logger.info("Log-likelihood consistency check passed.")


def get_moves(config, samples_fname):
    """
    Return the emcee moves (with weights) of the current chain segment.

    The stretch move is used for all but the mode-hop fraction of steps,
    which use the mode-hop move (both as recorded for the segment, see
    `get_mode_hops()`). The ``family-mixture`` move proposes from the family
    proposals saved in the samples file by initial_walkers.py.
    """

    mode_hops = get_mode_hops(samples_fname, config)
    _logger.info(
        "Mode hops: %s for a fraction %g of steps.",
        mode_hops["move"],
        mode_hops["fraction"],
    )
    if mode_hops["move"] == "differential-evolution":
        mode_hop = DEMove(gamma0=1.0)
    else:
        assert mode_hops["move"] == "family-mixture"
        proposals = load_proposals(samples_fname)
        _logger.info(
            "Mode hops propose from a mixture of %d family proposals.",
            len(proposals),
        )
        mode_hop = MHMove(FamilyMixtureProposal(proposals))
    return [
        (StretchMove(), 1.0 - mode_hops["fraction"]),
        (mode_hop, mode_hops["fraction"]),
    ]


def main(config):
    """Avoid polluting global namespace."""

    setup_process(task="mcmc_sampling", **vars(config))

    config.changed_likelihood, config.ticid_select_table = (
        detect_likelihood_change(config.tic_id, config)
    )
    _logger.info(
        "Preparing to sample TIC ID %d, %s log-likelihood change",
        config.tic_id,
        "with" if config.changed_likelihood else "without",
    )

    samples_fname = config.samples_fname_pattern.format(tic_id=config.tic_id)
    backend, final_run = get_backend(samples_fname, config)
    if config.force_restart:
        final_run = False
    # The samples file exists by now (get_backend() records the default
    # interpolation in a new one), so its interpolation is always defined.
    log_likelihood = (
        LogLikelihoodPriorsOnly if config.priors_only else LogLikelihood
    )(
        config.tic_id,
        overwrite_cache=config.overwrite_cache,
        isochrone_interpolation=get_isochrone_interpolation(samples_fname),
    )
    if log_likelihood.sed_recomputed:
        config.changed_likelihood = True

    initial_state = None
    if backend.iteration == 0:
        with h5py.File(backend.filename, "r") as samples_file:
            has_prelim = "prelim_mcmc_0" in samples_file
        if has_prelim:
            backend, initial_state, final_run = (
                restart_after_likelihood_change(
                    backend, config, log_likelihood, final_run
                )
                if config.changed_likelihood
                else restart_sampling(backend, config, log_likelihood)
            )
        elif config.initial_state_from:
            initial_state, final_run = get_previous_last_step(
                config.initial_state_from,
                log_likelihood,
                config,
                backend.shape[0],
            )
        else:
            initial_state = FindStartingPositions(log_likelihood)(config)
        _logger.info("Full set of initial positions found. Starting sampling.")
    else:
        if config.initial_state_from:
            _logger.info(
                "Ignoring --initial-state-from: %s already has a chain.",
                repr(backend.filename),
            )
        if config.changed_likelihood:
            backend, initial_state, final_run = restart_after_likelihood_change(
                backend, config, log_likelihood, final_run
            )
        elif not final_run and backend.iteration >= config.restart_steps:
            backend, initial_state, final_run = restart_sampling(
                backend, config, log_likelihood
            )
        else:
            check_log_likelihood_consistency(backend, log_likelihood, config)

    with h5py.File(backend.filename, "r+") as samples_f:
        samples_f["mcmc"].attrs["final_run"] = final_run

    if config.starting_positions_only:
        return

    if config.changed_likelihood:
        with Session.begin() as db_session:  # pylint: disable=no-member
            db_session.execute(
                update(
                    get_ticid_select_tables(
                        config.ticid_select_table, must_exist=True
                    )[0]
                )
                .filter_by(id=config.tic_id)
                .values(status=config.continue_status)
            )

    while True:
        _logger.info(
            "Starting%s MCMC run with initial state:\n%s.",
            " final" if final_run else "",
            repr(initial_state),
        )
        with ProcessPoolExecutor(
            max_workers=config.num_parallel,
            initializer=setup_process_map,
            initargs=(vars(config),),
            max_tasks_per_child=config.worker_max_tasks,
        ) as pool:
            EnsembleSampler(
                *backend.shape,
                log_likelihood,
                backend=backend,
                pool=pool,
                moves=get_moves(config, backend.filename),
            ).run_mcmc(
                initial_state,
                nsteps=config.max_mcmc_steps
                or (
                    1024**2
                    if final_run
                    else (
                        (int(backend.iteration / config.restart_steps) + 1)
                        * config.restart_steps
                        - backend.iteration
                    )
                ),
                skip_initial_state_check=(
                    initial_state is None and not config.changed_likelihood
                ),
            )
            # Steps are written to the HDF5 file in batches; the restart
            # below reads the chain from it.
            backend.flush()
            if not final_run:
                backend, initial_state, final_run = restart_sampling(
                    backend, config, log_likelihood
                )


if __name__ == "__main__":
    numpy.set_printoptions(edgeitems=20)
    try:
        main(parse_command_line())
    except CorruptSamplesError:
        # Already logged as CRITICAL. The launcher loop stops retrying after
        # a few of these in a row (they may also come from a storage outage).
        raise SystemExit(3) from None
