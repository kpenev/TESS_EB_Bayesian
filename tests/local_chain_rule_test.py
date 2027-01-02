"""
Test when post-processing runs the local chains of small groups.

The main chain is that of `negligible_groups_test.py`: 2000 steps, with one
large group, two small groups that matter and two that are dropped. With an
accepted error far below the main chain's, no local chain may run: the target
stops for more main-chain sampling, naming the small groups left without
weights, and the release must refuse it. The local chains must run if the review then accepts a larger error,
continuing the same file, or if the main chain is long enough.

Run with the pipeline's scripts on the path (about 3 minutes):

    PYTHONPATH=scripts python3 tests/local_chain_rule_test.py
"""

import logging
from os import path
import sys
from tempfile import mkdtemp

import h5py
import numpy

from postprocess import main as postprocess, parse_command_line
from prepare_sample_release import read_target

from negligible_groups_test import (
    _ToyMainChain,
    _num_steps,
    _report,
    _simulate,
    _write_samples,
)


def _run(directory, output, *options):
    """
    Post-process the toy with some options.

    Returns:
        (RegionRule, dict, set, set):    The rule, the results file's
        attributes, the regions with results and the names of its local
        chains.
    """

    config = parse_command_line(
        [
            "1",
            "--burn-in=0",
            "--thin=1",
            "--local-chains",
            "--num-parallel=8",
            # Each mode is a Gaussian.
            "--bridge-max-components=2",
            "--bridge-mixture-inits=1",
            "--local-chain-run-steps=500",
            "--extension-max-local-steps=500",
            f"--samples-fname-pattern={directory}/{{tic_id}}_samples.h5",
            f"--postprocess-fname-pattern={directory}/{output}.h5",
            *options,
        ]
    )
    rule = postprocess(config, _ToyMainChain(config))[0]
    with h5py.File(path.join(directory, f"{output}.h5"), "r") as results:
        return (
            rule,
            dict(results.attrs),
            set(results.attrs["regions"].tolist()),
            set(results.get("local_chains", ())),
        )


def _is_releasable(directory, output):
    """Return whether the release accepts the results, and why if not."""

    try:
        read_target(
            path.join(directory, "1_samples.h5"),
            path.join(directory, f"{output}.h5"),
        )
    except RuntimeError as error:
        return False, str(error)
    return True, ""


def _check_waits(rule, attributes, regions, local_chains):
    """Check that no local chain ran, and that the review says so."""

    unweighed = rule.unweighed_regions
    named = ", ".join(str(region) for region in unweighed)
    return [
        _report(
            "large error: no local chain",
            len(unweighed) == 2 and not local_chains,
            f"waiting {unweighed}, local chains {sorted(local_chains)}",
        ),
        _report(
            "only large regions have results",
            regions == set(rule.large_regions)
            and attributes["unweighed_regions"].tolist() == unweighed
            and not attributes["converged"],
            f"{sorted(regions)}, waiting {attributes['unweighed_regions']}",
        ),
        _report(
            "the review asks for main-chain sampling and names the groups",
            attributes["stop_reason"].startswith("review: main-chain sampling")
            and attributes["stop_reason"].endswith(f"small regions {named}"),
            attributes["stop_reason"],
        ),
    ]


def _check_runs(label, waited, result):
    """Check that the local chains of the regions that waited ran."""

    rule, attributes, regions, local_chains = result
    return _report(
        label,
        rule.small_regions == waited
        and len(local_chains) == len(waited)
        and regions == set(rule.large_regions + waited)
        and attributes["unweighed_regions"].size == 0,
        f"local chains {sorted(local_chains)}, regions {sorted(regions)}: "
        f"{attributes['stop_reason']}",
    )


def main():
    """Run the checks; exit with 1 if any fails."""

    directory = mkdtemp()
    _write_samples(
        path.join(directory, "1_samples.h5"),
        _simulate(numpy.random.default_rng(0)),
    )
    low_error = "--convergence-max-error=0.0005"
    waiting = _run(directory, "error", low_error)
    results = _check_waits(*waiting)
    waited = waiting[0].unweighed_regions
    releasable, refusal = _is_releasable(directory, "error")
    results.append(
        _report(
            "the release refuses groups without weights",
            not releasable
            and f"no weights for small regions {waited}" in refusal,
            refusal,
        )
    )
    results.append(
        _check_runs(
            "larger accepted error: local chains run",
            waited,
            _run(directory, "error"),
        )
    )
    releasable, refusal = _is_releasable(directory, "error")
    results.append(
        _report(
            "the release accepts them once they have weights",
            releasable,
            refusal or "no error",
        )
    )
    results.append(
        _check_runs(
            "long main chain: local chains run",
            waited,
            _run(
                directory,
                "steps",
                low_error,
                f"--local-chain-min-main-steps={_num_steps}",
            ),
        )
    )
    print(f"{sum(results)} of {len(results)} checks passed.")
    sys.exit(not all(results))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
