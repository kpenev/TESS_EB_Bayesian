"""
Test the logic of the automatic extensions with a mock target.

The mock's error budget follows a simple model at each quantile: a fixed
(main-chain) variance, a small region's local-chain variance falling as
1/steps, and each region's draw variance falling as 1/batches. Each scenario
checks why `extensions.extend_target()` stops, and the order of what it
extends (TEC-142 comments of 2026-12-03 on the extensions).

Run with the pipeline's scripts on the path:

    PYTHONPATH=scripts python3 tests/extensions_loop.py
"""

from types import SimpleNamespace

import numpy

from error_budget import QuantileBudget
from extensions import extend_target

_config = SimpleNamespace(
    convergence_max_error=0.01,
    bridge_draws=5000,
    extension_main_margin=0.8,
    extension_local_margin=0.9,
    extension_max_draws=50000,
    extension_max_local_steps=20000,
    local_chain_max_steps=5000,
    bridge_min_useful_draws=10,
)


class _MockTarget:
    """A target whose budget follows a simple model of its variances."""

    def __init__(self, model, declared=(), failed=()):
        """
        Set up the model.

        Args:
            model(dict):    For each quantile (name), ``fixed`` (variance),
                ``local`` (each small region's variance at 5000 steps) and
                ``draws`` (each region's draw variance at one batch).

            declared([str]):    The small regions whose local chains were
                declared converged by hand.

            failed([str]):    The regions whose bridges failed.
        """

        self._model = model
        self._failed = list(failed)
        half = SimpleNamespace(draw_variance=1.0)
        bridge = SimpleNamespace(halves=[(half, 1), (half, 1)])
        self.masses = {
            region: SimpleNamespace(estimate=bridge) for region in failed
        }
        self._declared = declared
        self._batches = {"large": 1, "other": 1, "small": 1}
        self._steps = {
            region: 5000
            for parts in model.values()
            for region in parts["local"]
        }
        self.actions = []
        self.budget = self._get_budget()

    def _get_budget(self):
        """Return the budget rows of the current state."""

        rows = []
        for name, parts in self._model.items():
            variances = {
                region: (
                    draw / self._batches[region],
                    (
                        parts["local"][region] * 5000 / self._steps[region]
                        if region in parts["local"]
                        else 0.0
                    ),
                    parts["fixed"] if region == "large" else 0.0,
                )
                for region, draw in parts["draws"].items()
            }
            totals = numpy.sum(list(variances.values()), axis=0)
            upper = numpy.sqrt(totals.sum())
            rows.append(
                QuantileBudget(
                    name,
                    0.5,
                    0.0,
                    0.9 * upper,
                    upper,
                    numpy.sqrt(totals[1] + totals[2]),
                    numpy.sqrt(totals[2]),
                    variances,
                    {},
                    bool(0.9 * upper <= _config.convergence_max_error),
                )
            )
        return rows

    def get_draw_batches(self, region):
        """Return a region's batches of draws per half."""

        return self._batches[region]

    def get_failed_regions(self):
        """Return the regions whose bridge failed."""

        return self._failed

    def is_large(self, region):
        """Return whether the main chain samples a region."""

        return region != "small"

    def get_local_steps(self, region):
        """Return a small region's local-chain steps."""

        return self._steps[region]

    def is_extendable(self, region):
        """Return whether a small region's local chain may be extended."""

        assert region in self._steps
        return region not in self._declared

    def extend_local_chain(self, region):
        """Add one run of steps to a small region's local chain."""

        assert self.is_extendable(region)
        assert self._steps[region] < _config.extension_max_local_steps
        self._steps[region] += _config.local_chain_max_steps
        self.actions.append(("local", region, self._steps[region]))
        self.budget = self._get_budget()

    def add_draws(self, region, batches):
        """Bring a region's draws up to a number of batches."""

        assert batches > self._batches[region]
        self._batches[region] = batches
        self.actions.append(("draws", region, batches))
        self.budget = self._get_budget()


def _model(fixed, local, draws):
    """
    Return a one-quantile model, variances in units of 1e-5.

    ``local`` is that of the region "small", or a dict of several regions'.
    """

    if not isinstance(local, dict):
        local = {"small": local}
    return {
        "x": {
            "fixed": fixed * 1e-5,
            "local": {region: value * 1e-5 for region, value in local.items()},
            "draws": {
                region: value * 1e-5
                for region, value in zip(("large", "other", "small"), draws)
            },
        }
    }


def _check(label, target, expected_reason, check_actions):
    """Run the loop on a mock target and report whether it behaved."""

    reason = extend_target(target, _config)
    passed = reason.startswith(expected_reason) and check_actions(
        target.actions
    )
    print(
        f"{'PASS' if passed else 'FAIL'} {label}: {reason}; actions "
        f"{target.actions}"
    )
    return passed


def main():
    """Run every scenario."""

    # The limit L = 0.01 is a variance of 10 (units of 1e-5); 0.8 L is 6.4,
    # 0.9 L is 8.1.
    results = [
        _check(
            "main-chain part too large",
            _MockTarget(_model(7.0, 1.0, (5.0, 1.0, 0.5))),
            "review: main-chain sampling",
            lambda actions: not actions,
        ),
        _check(
            "main-chain part too large, a small region's bridge failed",
            _MockTarget(_model(7.0, 1.0, (5.0, 1.0, 0.5)), failed=("small",)),
            "review: main-chain sampling (x 0.5 quantile: 0.0084 with "
            "unlimited draws and local-chain steps); bridge failed: region "
            "small has",
            lambda actions: not actions,
        ),
        _check(
            "converged except for a small region's failed bridge",
            _MockTarget(_model(1.0, 1.0, (1.0, 1.0, 0.5)), failed=("small",)),
            "review: bridge failed: region small has",
            lambda actions: not actions,
        ),
        _check(
            "main-chain part too large, a large region's bridge failed",
            _MockTarget(_model(7.0, 1.0, (5.0, 1.0, 0.5)), failed=("large",)),
            "review: bridge failed: region large has",
            lambda actions: not actions,
        ),
        _check(
            "local chain first, then draws, then converged",
            _MockTarget(_model(4.0, 12.0, (6.0, 2.0, 1.0))),
            "converged",
            lambda actions: actions[0][0] == "local"
            and actions[-1][0] == "draws"
            and all(
                action[0] == "draws"
                for action in actions[
                    [action[0] for action in actions].index("draws") :
                ]
            ),
        ),
        _check(
            "draws alone, regions taking turns",
            _MockTarget(_model(4.0, 0.0, (9.0, 8.0, 0.0))),
            "converged",
            lambda actions: {action[1] for action in actions}
            == {"large", "other"},
        ),
        _check(
            "draws beyond the cap",
            _MockTarget(_model(6.0, 0.0, (400.0, 0.0, 0.0))),
            "review: draws",
            lambda actions: not actions,
        ),
        _check(
            "local chain at its cap",
            _MockTarget(_model(4.0, 200.0, (1.0, 1.0, 1.0))),
            "review: local chain",
            lambda actions: actions
            and actions[-1]
            == ("local", "small", _config.extension_max_local_steps),
        ),
        _check(
            "local chain declared converged",
            _MockTarget(
                _model(4.0, 12.0, (1.0, 1.0, 1.0)), declared=("small",)
            ),
            "review: local chains declared converged",
            lambda actions: not actions,
        ),
        _check(
            "one local chain at its cap, the other still gets its steps",
            _MockTarget(
                _model(4.0, {"small": 4000.0, "other": 12.0}, (1.0, 1.0, 1.0))
            ),
            "review: local chain of region small at its cap",
            lambda actions: [action[1:] for action in actions]
            == [
                ("small", 10000),
                ("small", 15000),
                ("small", 20000),
                ("other", 10000),
                ("other", 15000),
            ],
        ),
        _check(
            "one local chain at its cap, the other needs no steps",
            _MockTarget(
                _model(4.0, {"small": 4000.0, "other": 1.0}, (1.0, 1.0, 1.0))
            ),
            "review: local chain of region small at its cap",
            lambda actions: {action[1] for action in actions} == {"small"},
        ),
        _check(
            "one local chain declared converged, the other gets its steps",
            _MockTarget(
                _model(4.0, {"small": 4000.0, "other": 12.0}, (1.0, 1.0, 1.0)),
                declared=("small",),
            ),
            "review: local chains declared converged",
            lambda actions: [action[1:] for action in actions]
            == [("other", 10000), ("other", 15000)],
        ),
        _check(
            "the worst quantile is stuck, another one is not",
            _MockTarget(
                {
                    "x": _model(4.0, 4000.0, (1.0, 1.0, 1.0))["x"],
                    "y": _model(4.0, {"other": 12.0}, (1.0, 1.0, 1.0))["x"],
                }
            ),
            "review: local chain of region small at its cap",
            lambda actions: actions[-1] == ("local", "other", 15000),
        ),
    ]
    print(f"{sum(results)} of {len(results)} scenarios passed.")


if __name__ == "__main__":
    main()
