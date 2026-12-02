"""
Test the convergence of each large walker group of the main chain (TEC-142).

Groups whose walkers do not mix are tested separately, at the group's own
quantiles of several quantities, using only the steps inside the group (see
`walker_mixing.py`). How much the error of a group matters depends on its
weight, so the errors are combined with the weights found by bridge sampling.
"""

from collections import namedtuple
import logging

import numpy

from sample_params import SampleParams
from walker_mixing import scan_discards

_logger = logging.getLogger(__name__)

QuantileTest = namedtuple(
    "QuantileTest", ["quantity", "level", "value", "error", "mixing"]
)
"""
The convergence of one quantile of one quantity in one group.

Attributes:
    quantity(str):    The quantity.

    level(float):    The fraction of the group's positions below the quantile.

    value(float):    The quantile of the group's positions after its discard.

    error(float):    The error of the fraction below it, or the largest
        possible one if the quantile has not converged.

    mixing(MixingResult):    How walkers mix between the positions below and
        above the quantile, after the group's discard. The quantile has
        converged if they do.
"""

GroupConvergence = namedtuple("GroupConvergence", ["discard", "tests"])
"""
The convergence of one group.

Attributes:
    discard(int):    The steps to discard at the start of the window.

    tests([QuantileTest]):    The test of each quantile of each quantity.
"""


def get_quantities(blobs, log_prob):
    """
    Return the quantities whose convergence is tested, for any chain.

    These are the same as in the convergence plots
    (``bui/select_ticids/plots.py``), with the log-probability added: it
    enters the bridge's estimate of a region's mass directly, and depends on
    parameters the others do not. The eccentricity and argument of periapsis
    are replaced by e cos w and e sin w, because w jumps at +-180 degrees and
    means nothing for circular orbits.

    Args:
        blobs(array):    The chain's blobs (the physical parameters, in the
            order of `SampleParams`), shape (steps, walkers, parameters).

        log_prob(array):    The chain's log-probabilities, shape (steps,
            walkers).

    Returns:
        dict:    The value at each of the chain's positions, shape (steps,
        walkers), of each quantity.
    """

    def get_blob(name):
        """Return the values of one sampling parameter."""

        return blobs[..., SampleParams._fields.index(name)]

    periapsis = numpy.radians(get_blob("w"))
    quantities = {
        name: get_blob(name).copy()
        for name in [
            "mtotal",
            "mratio",
            "age_gyr",
            "meh",
            "per",
            "primary_impact_param",
            "eclipse_time",
        ]
    }
    quantities["ecosw"] = get_blob("ecc") * numpy.cos(periapsis)
    quantities["esinw"] = get_blob("ecc") * numpy.sin(periapsis)
    quantities["log_prob"] = log_prob
    return quantities


def test_quantiles(steps, quantities, levels):
    """
    Test the convergence of a group's quantiles after one discard.

    Args:
        steps(GroupSteps):    The steps in the group after the discard.

        quantities(dict):    The values of each quantity (see
            `get_quantities()`).

        levels([float]):    The fractions of positions below the quantiles to
            test.

    Returns:
        [QuantileTest]:    The test of each quantile of each quantity.
    """

    tests = []
    for name, values in quantities.items():
        quantiles = numpy.quantile(steps.get_values(values), levels)
        for level, value in zip(levels, quantiles):
            mixing = steps.test_mixing(
                values <= value, require_first_order=False
            )
            error = max(level, 1 - level)
            if mixing.mixed:
                error = min(error, mixing.fit.get_share_error())
            tests.append(QuantileTest(name, level, value, error, mixing))
    return tests


def test_group(in_group, quantities, levels):
    """
    Find the start discard for a group, testing its convergence after it.

    All quantiles are tested after each discard, so the discard applies to all
    of them: the discard is the fewest steps after which the most of them
    converge.

    Args:
        in_group(array):    Whether each position is in the group, shape
            (steps, walkers).

        quantities(dict):    The values of each quantity (see
            `get_quantities()`).

        levels([float]):    The fractions of positions below the quantiles to
            test.

    Returns:
        GroupConvergence:    The convergence of the group.
    """

    best = None
    most_converged = -1
    for steps in scan_discards(in_group):
        tests = test_quantiles(steps, quantities, levels)
        num_converged = sum(test.mixing.mixed for test in tests)
        if num_converged > most_converged:
            best = GroupConvergence(steps.discard, tests)
            most_converged = num_converged
        if num_converged == len(tests):
            break
    return best


def test_groups(main_chain, labels, masses, config):
    """
    Test the convergence of a target's large groups, and log the results.

    Args:
        main_chain(MainChain):    The main chain.

        labels(array):    The group of each of its positions after merges,
            shape (steps, walkers).

        masses(dict):    The `RegionMass` of each large group to test.

        config:    The command line configuration (``burn_in``, ``thin``,
            ``convergence_quantiles`` and ``convergence_max_error``).

    Returns:
        (dict, bool):
            The `GroupConvergence` of each group, and whether the errors of
            all quantiles, combined with the groups' weights, are at most
            ``config.convergence_max_error``.
    """

    quantities = get_quantities(
        main_chain.backend.get_blobs(discard=config.burn_in, thin=config.thin),
        main_chain.log_prob,
    )
    groups = {}
    for group in masses:
        groups[group] = test_group(
            labels == group, quantities, config.convergence_quantiles
        )
        _logger.info(
            "Group %d: discard %d steps after the burn-in; %d of %d quantiles "
            "have converged.",
            group,
            groups[group].discard * config.thin,
            sum(test.mixing.mixed for test in groups[group].tests),
            len(groups[group].tests),
        )
    converged = True
    for tests in zip(*(convergence.tests for convergence in groups.values())):
        # The same quantity and level in each group.
        error = numpy.sqrt(
            sum(
                (masses[group].weight * test.error) ** 2
                for group, test in zip(groups, tests)
            )
        )
        converged = converged and bool(error <= config.convergence_max_error)
        _logger.info(
            "%s, %g quantile: error %.4f of the fraction below it (%s).",
            tests[0].quantity,
            tests[0].level,
            error,
            ", ".join(
                f"group {group}: {test.error:.4f}"
                + ("" if test.mixing.mixed else " not converged")
                for group, test in zip(groups, tests)
            ),
        )
    _logger.info(
        "The large groups have %sconverged.", "" if converged else "not "
    )
    return groups, converged
