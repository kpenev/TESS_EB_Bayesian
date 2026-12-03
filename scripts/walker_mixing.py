"""
Test how well walkers mix inside a group of the main chain (TEC-142).

A yes/no property of the walkers' positions (e.g. which half of a split they
are in, or whether a parameter is below some value) is modeled as a 2-state
Markov chain, with all walkers following the same one: transitions are counted
within each walker and summed over the walkers (Raftery & Lewis, with the
walkers as replicates). Counting the walkers in each state instead would hide
which walker moved.

Only steps inside the group are used, in order. Those of a reversible Markov
chain are themselves a Markov chain, whose equilibrium is the posterior
restricted to the group, so walkers may enter and leave.
"""

from collections import namedtuple
from functools import cache

import numpy

MixingResult = namedtuple(
    "MixingResult",
    ["mixed", "discard", "fit", "mean_steps", "drift", "drift_error"],
)
"""
Whether walkers mix in one property after a discard.

Attributes:
    mixed(bool):    Whether they do (see `GroupSteps.test_mixing()`).

    discard(int):    The steps discarded at the start of the window.

    fit(TwoStateFit):    The fit to the steps after the discard.

    mean_steps(float):    The mean number of steps in the group of the walkers
        ever in it, after the discard.

    drift(float):    The change of the share of the property, after the
        discard (see `GroupSteps.get_drift()`).

    drift_error(float):    The error of ``drift``.
"""


class TwoStateFit:
    """
    A first-order 2-state Markov chain fitted to all walkers together.

    The steps are thinned by the smallest amount at which, and at every
    doubling of which, BIC prefers a first-order chain over a second-order
    one. Thinning a first-order chain leaves it first-order, but when walkers
    rarely move between consecutive steps, the test cannot see a longer
    memory. The second-order chain has one more parameter for each of the two
    previous states.

    The move probabilities are assumed not to change with time, so the steps
    given must be those left after any start discard. The fit is repeated for
    each discard tried (see `scan_discards()`).

    Attributes:
        thin(int):    The thinning used: the largest one tried if a
            first-order chain is never preferred.

        first_order(bool):    Whether a first-order chain is preferred at that
            thinning.

        move_probabilities(array):    The probability of leaving each state in
            one (thinned) step.

        num_pairs(int):    The number of (thinned) transitions fitted.
    """

    # The entry of the states array past a walker's last step.
    no_state = 2

    @staticmethod
    def _count_triples(states):
        """Return how often each 3 consecutive states occur in a walker."""

        num_symbols = TwoStateFit.no_state + 1
        return (
            numpy.bincount(
                (
                    num_symbols**2 * states[:-2]
                    + num_symbols * states[1:-1]
                    + states[2:]
                ).ravel(),
                minlength=num_symbols**3,
            )
            .reshape(3 * (num_symbols,))[:2, :2, :2]
            .astype(float)
        )

    @staticmethod
    def _prefer_first_order(triples):
        """Return whether BIC prefers order 1 over 2 given triples' counts."""

        def get_sum(counts):
            """Return the sum of n ln(n) over the counts."""

            counts = counts[counts > 0]
            return (counts * numpy.log(counts)).sum()

        num_triples = triples.sum()
        if num_triples == 0:
            return False
        pairs = triples.sum(axis=0)
        log_likelihood_gain = (
            get_sum(triples)
            - get_sum(triples.sum(axis=2))
            - get_sum(pairs)
            + get_sum(pairs.sum(axis=1))
        )
        # Twice the gain vs. 2 extra parameters times ln(number of triples).
        return log_likelihood_gain <= numpy.log(num_triples)

    def __init__(self, states, max_thin):
        """
        Find the thinning and fit the chain.

        Args:
            states(array):    The state (0 or 1) of each walker at each of its
                steps, shape (steps, walkers) and type int8, with `no_state`
                past the last step of walkers that have fewer.

            max_thin(int):    The largest thinning to try.
        """

        @cache
        def is_first_order(thin):
            """Return whether BIC prefers order 1 at one thinning."""

            return self._prefer_first_order(self._count_triples(states[::thin]))

        def stays_first_order(thin):
            """Return whether BIC prefers order 1 at every doubling too."""

            while thin <= max_thin:
                if not is_first_order(thin):
                    return False
                thin *= 2
            return True

        for thin in range(1, max_thin + 1):
            self.first_order = stays_first_order(thin)
            if self.first_order:
                break
        self.thin = thin
        pairs = self._count_triples(states[::thin]).sum(axis=0)
        self.num_pairs = int(pairs.sum())
        num_moves = numpy.array([pairs[0, 1], pairs[1, 0]])
        num_starts = pairs.sum(axis=1)
        # No step starts in a state never visited: 0 instead of 0 / 0.
        self.move_probabilities = num_moves / numpy.maximum(num_starts, 1)

    def get_burn_in(self, tolerance=1e-3):
        """
        Return the steps until the starting state is forgotten.

        Args:
            tolerance(float):    How close the probability of being in either
                state must get to its equilibrium value.

        Returns:
            float:    The steps (not thinned). Infinity if walkers move one
            way only (one state is draining), never, or at every step.
        """

        total = self.move_probabilities.sum()
        if self.move_probabilities.min() == 0 or total == 2:
            return numpy.inf
        if total == 1:
            # The next state does not depend on the current (log(0) below).
            return 0.0
        return (
            self.thin
            * numpy.log(tolerance * total / self.move_probabilities.max())
            / numpy.log(abs(1 - total))
        )

    def get_share_error(self):
        """
        Return the error of the fraction of steps in each state.

        Infinity unless walkers move both ways (see `get_burn_in()`).
        """

        total = self.move_probabilities.sum()
        if self.move_probabilities.min() == 0:
            return numpy.inf
        return numpy.sqrt(
            (2 - total)
            * self.move_probabilities.prod()
            / (total**3 * self.num_pairs)
        )

    def get_mean_variance(self, num_steps, share):
        """
        Return the variance of the mean state of a walker's successive steps.

        In equilibrium, each step multiplies the expected departure of a
        walker's state from its mean by a factor lambda (``memory``). So the
        covariance of states k steps apart is p (1 - p) lambda^k, with p the
        ``share``. The variance of the mean of n steps is the sum over all
        pairs of steps, divided by n^2:

            p (1 - p) / n^2 (n + 2 sum_{k=1}^{n-1} (n - k) lambda^k)

        where the sum is n lambda / (1 - lambda)
        - lambda (1 - lambda^n) / (1 - lambda)^2. For large n this tends to
        p (1 - p) (1 + lambda) / (n (1 - lambda)), but it holds for any n, even
        fewer steps than it takes to forget the starting state. The fit has
        every `thin`-th step, so lambda^thin is 1 minus the sum of the move
        probabilities (if that is negative, lambda is set to 0, which
        overestimates the variance).
        Walkers must move both ways (see `get_burn_in()`).

        Args:
            num_steps(array):    The number of (not thinned) steps averaged,
                for each walker.

            share(float):    The fraction of steps in state 1.

        Returns:
            array:    The variance for each walker.
        """

        memory = max(1 - self.move_probabilities.sum(), 0) ** (1 / self.thin)
        return (share * (1 - share) / num_steps) * (
            (1 + memory) / (1 - memory)
            - 2
            * memory
            * (1 - memory**num_steps)
            / (num_steps * (1 - memory) ** 2)
        )


class GroupSteps:
    """
    The steps of each walker inside a group, in order, after a discard.

    Attributes:
        discard(int):    The steps discarded at the start, of all walkers (in
            the group or not).

        mean_steps(float):    The mean number of steps in the group of the
            walkers ever in it (0 if there are none).

        max_steps(int):    The most steps of any walker in the group.
    """

    def __init__(self, in_group, discard):
        """
        Find each walker's steps.

        Args:
            in_group(array):    Whether each position is in the group, shape
                (steps, walkers).

            discard(int):    The steps to discard at the start, of all walkers
                (in the group or not).
        """

        self.discard = discard
        in_group = in_group[discard:]
        self._in_group = in_group
        num_steps = in_group.sum(axis=0)
        self.max_steps = int(num_steps.max())
        self.mean_steps = (
            num_steps[num_steps > 0].mean() if self.max_steps else 0.0
        )
        # Each walker's steps in the group first, in their original order.
        self._order = numpy.argsort(~in_group, axis=0, kind="stable")[
            : self.max_steps
        ]
        self._past_last = numpy.arange(self.max_steps)[:, None] >= num_steps

    def get_states(self, indicator):
        """
        Return the walkers' states at their steps, as `TwoStateFit` needs.

        Args:
            indicator(array):    Whether each position (before the discard)
                has the property, shape (steps, walkers).

        Returns:
            array:    The states, shape (`max_steps`, walkers).
        """

        states = numpy.take_along_axis(
            indicator[self.discard :].astype(numpy.int8), self._order, axis=0
        )
        states[self._past_last] = TwoStateFit.no_state
        return states

    def get_values(self, values):
        """
        Return the values at all the steps, of all walkers.

        Args:
            values(array):    The value at each position (before the discard),
                shape (steps, walkers).

        Returns:
            array:    The values in the group, 1-D.
        """

        return values[self.discard :][self._in_group]

    def get_fit(self, indicator):
        """
        Return the fit to a property, thinned by up to a tenth of `max_steps`.

        Args:
            indicator(array):    See `get_states()`.

        Returns:
            TwoStateFit:    The fit.
        """

        return TwoStateFit(
            self.get_states(indicator), max(self.max_steps // 10, 1)
        )

    def get_drift(self, indicator, fit, early=0.1, late=0.5):
        """
        Return how much the share of a property changes after the discard.

        This is Geweke's test, with errors from the fit: the share of the
        positions in the group which have the property is compared between
        the first and the last part of what remains, cut at the same steps
        for all walkers.

        Args:
            indicator(array):    See `get_states()`.

            fit(TwoStateFit):    The fit to the property.

            early(float):    The fraction of what remains in the first part.

            late(float):    The fraction of what remains in the last part.

        Returns:
            (float, float):
                The difference between the shares (first minus last part) and
                its error. NaN unless walkers move both ways and both parts
                have positions in the group.
        """

        indicator = indicator[self.discard :] & self._in_group
        share = indicator.sum() / self._in_group.sum()

        def get_part(part):
            """Return the share and its variance in a slice of the steps."""

            num_steps = self._in_group[part].sum(axis=0)
            num_steps = num_steps[num_steps > 0]
            total = num_steps.sum()
            if total == 0:
                return numpy.nan, numpy.nan
            return (
                indicator[part].sum() / total,
                (num_steps**2 * fit.get_mean_variance(num_steps, share)).sum()
                / total**2,
            )

        if fit.move_probabilities.min() == 0:
            return numpy.nan, numpy.nan
        num_steps = len(indicator)
        early_share, early_variance = get_part(
            slice(max(int(early * num_steps), 1))
        )
        late_share, late_variance = get_part(
            slice(num_steps - int(late * num_steps), None)
        )
        return (
            early_share - late_share,
            numpy.sqrt(early_variance + late_variance),
        )

    def test_mixing(self, indicator, require_first_order, max_drift=3.0):
        """
        Test if walkers mix in a property after the discard.

        They do if the burn-in fitted to the steps is at most the discard,
        the walkers ever in the group have, on average, at least as many
        steps left in it as that burn-in (a burn-in fitted to fewer steps
        than itself comes out too short when they miss the slowest
        relaxation), and the steps do not drift (see `get_drift()`): the fit
        assumes move probabilities that do not change with time. Whether the
        steps left are enough for the errors needed is decided elsewhere
        (stage C of TEC-142).

        Args:
            indicator(array):    See `get_states()`.

            require_first_order(bool):    Whether walkers do not mix if a
                first-order chain is not preferred at any thinning.

            max_drift(float):    The drift must be less than this many times
                its error.

        Returns:
            MixingResult:    The outcome.
        """

        fit = self.get_fit(indicator)
        drift, drift_error = self.get_drift(indicator, fit)
        mixed = bool(
            fit.get_burn_in() <= min(self.discard, self.mean_steps)
            and (fit.first_order or not require_first_order)
            and abs(drift) < max_drift * drift_error
        )
        return MixingResult(
            mixed, self.discard, fit, self.mean_steps, drift, drift_error
        )


def scan_discards(in_group, discard_step=0.02, first=0):
    """
    Discard more and more steps from the start, over the whole window.

    Whether enough steps are left after a discard depends on the property
    tested (see `GroupSteps.test_mixing()`), so the scan only stops when no
    walker has any step left in the group. The same steps are discarded for
    all walkers: discarding instead each walker's own first steps in the
    group would remove those after late entries but keep those before exits.

    Args:
        in_group(array):    Whether each position is in the group, shape
            (steps, walkers).

        discard_step(float):    The discards tried are multiples of this
            fraction of the window.

        first(int):    The first discard tried; the later ones are this plus
            multiples of the step.

    Yields:
        GroupSteps:    The steps after each discard, fewest discarded first,
        starting with `first`.
    """

    step = max(int(discard_step * in_group.shape[0]), 1)
    for discard in range(first, in_group.shape[0], step):
        steps = GroupSteps(in_group, discard)
        if steps.max_steps == 0:
            return
        yield steps


def find_start_discard(in_group, indicator):
    """
    Find the fewest steps to discard for walkers to mix in a property.

    Walkers do not mix if a first-order chain is not preferred at any
    thinning.

    Args:
        in_group(array):    Whether each position is in the group, shape
            (steps, walkers).

        indicator(array):    Whether each position has the property (same
            shape; only positions in the group matter).

    Returns:
        MixingResult:    The test after that discard. If walkers do not mix
        after any discard, the test after the longest one tried.
    """

    for steps in scan_discards(in_group):
        result = steps.test_mixing(indicator, require_first_order=True)
        if result.mixed:
            break
    return result
