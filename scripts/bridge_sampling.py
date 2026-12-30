"""
Bridge sampling of the mass of each confirmed region (step 4 of TEC-142).

So far: means over a region's samples with their errors by walker batch
means (`get_batch_mean()`), and the reference density of a region, a
Gaussian mixture fitted to samples of the region, with the number of
components chosen by how well the mixture matches the posterior on samples
held out from the fit, and the bridge estimate of a region's log evidence
from its samples and draws from that density (`estimate_log_evidence()`),
cross-fitted over two walker sets (`cross_fit_log_evidence()`). The region
rule for the draws is to come.
"""

from collections import namedtuple
from hashlib import sha1
import logging

import numpy
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.mixture import GaussianMixture

_logger = logging.getLogger(__name__)


class ReferenceDensity:
    """
    A Gaussian mixture as a normalized density in the chain's coordinates.

    The mixture is fitted in coordinates standardized by the fitted samples'
    mean and spread in each parameter (so the parameters' very different
    scales do not matter, e.g. for the covariance regularization), and its
    log-density is converted back with the standardization's Jacobian.
    """

    def __init__(self, mixture, mean, scale):
        """
        Wrap a mixture fitted to standardized samples.

        Args:
            mixture(GaussianMixture):    The mixture, fitted to samples
                standardized as ``(samples - mean) / scale``.

            mean(array):    The mean of each parameter used to standardize.

            scale(array):    The spread of each parameter used to
                standardize.
        """

        self.mixture = mixture
        self._mean = mean
        self._scale = scale
        self._log_jacobian = numpy.log(scale).sum()

    # The arrays that define a density, for saving it.
    _mixture_arrays = ("weights_", "means_", "covariances_")

    def get_arrays(self):
        """Return the arrays from which `from_arrays()` rebuilds the density."""

        arrays = {
            name.rstrip("_"): getattr(self.mixture, name)
            for name in self._mixture_arrays
        }
        arrays.update(mean=self._mean, scale=self._scale)
        return arrays

    @classmethod
    def from_arrays(cls, arrays):
        """
        Rebuild a density from the arrays `get_arrays()` returned.

        The log-density is the same to rounding as that of the fitted
        mixture (sklearn's precision factors are recomputed from the
        covariances).
        """

        mixture = GaussianMixture(
            n_components=len(arrays["weights"]), covariance_type="full"
        )
        for name in cls._mixture_arrays:
            setattr(mixture, name, numpy.asarray(arrays[name.rstrip("_")]))
        mixture.precisions_cholesky_ = numpy.linalg.cholesky(
            numpy.linalg.inv(mixture.covariances_)
        )
        return cls(
            mixture,
            numpy.asarray(arrays["mean"]),
            numpy.asarray(arrays["scale"]),
        )

    @property
    def num_components(self):
        """The number of mixture components."""

        return self.mixture.n_components

    def log_density(self, points):
        """Return the log-density at points (one per row)."""

        return (
            self.mixture.score_samples((points - self._mean) / self._scale)
            - self._log_jacobian
        )

    def draw(self, num_draws, rng):
        """
        Return independent draws from the density.

        Not ``self.mixture.sample()``: it reseeds from the mixture's integer
        ``random_state`` on every call (so it would repeat the same draws)
        and returns draws grouped by component. Cholesky factors suffice
        (not SVD as in numpy's ``multivariate_normal``): sklearn regularizes
        every covariance to be positive definite, and if one were not, the
        error is raised instead of drawing from a degenerate Gaussian.

        Args:
            num_draws(int):    How many draws.

            rng(numpy.random.Generator):    Chooses the components and the
                draws from them.

        Returns:
            array:    The draws, one per row, in random order.
        """

        components = rng.choice(
            self.mixture.n_components, size=num_draws, p=self.mixture.weights_
        )
        cholesky = numpy.linalg.cholesky(self.mixture.covariances_)
        standardized = self.mixture.means_[components] + numpy.einsum(
            "nij,nj->ni",
            cholesky[components],
            rng.standard_normal((num_draws, self._mean.size)),
        )
        return self._mean + self._scale * standardized


def fit_mixture(points, num_components, seed, config):
    """
    Return a Gaussian mixture fitted to samples, as a `ReferenceDensity`.

    Args:
        points(array):    The samples, one per row.

        num_components(int):    The number of mixture components.

        seed(int):    Seeds the initializations.

        config:    The command line configuration
            (``bridge_mixture_inits`` and ``bridge_mixture_max_iterations``).

    Returns:
        ReferenceDensity:    The fitted density (the best of the
            initializations).
    """

    mean = points.mean(axis=0)
    scale = points.std(axis=0)
    if (scale == 0).any():
        raise RuntimeError(
            f"Parameters {numpy.flatnonzero(scale == 0).tolist()} do not vary "
            "among the samples: no density can be fitted to them."
        )
    mixture = GaussianMixture(
        n_components=num_components,
        covariance_type="full",
        n_init=config.bridge_mixture_inits,
        max_iter=config.bridge_mixture_max_iterations,
        random_state=seed,
    ).fit((points - mean) / scale)
    if not mixture.converged_:
        raise RuntimeError(
            f"The {num_components}-component mixture did not converge in "
            f"{config.bridge_mixture_max_iterations} iterations."
        )
    return ReferenceDensity(mixture, mean, scale)


BatchMean = namedtuple(
    "BatchMean", ["mean", "variance", "effective_size", "effective_walkers"]
)


def get_batch_mean(values, walkers):
    """
    Return the mean of values over samples and its variance, by walker.

    Batch means with each walker as one batch: a walker's sum of the values
    is one measurement, and walkers are treated as independent (their
    correlation is weak, since at every step each walker is paired with a
    different, random one). Residuals S_w - n_w * mean allow walkers with
    different numbers of samples, e.g. walkers that leave and re-enter a
    region. Gaps, several stretches of one walker and the autocorrelation
    within a walker all end up inside its sum, so no autocorrelation time
    is estimated.

    Args:
        values(array):    The value at each sample along the last axis;
            leading axes are separate functions, each estimated on its own.

        walkers(array):    The walker of each sample, in any order.

    Returns:
        BatchMean:
            ``mean``, its ``variance`` and the ``effective_size`` (the
            variance of the values over the variance of their mean, at most
            the number of samples, which is also used where the values do
            not vary), each with the leading shape of ``values``; and the
            ``effective_walkers``, N^2 / sum of n_w^2 for N samples of which
            n_w are walker w's (a diagnostic of how many walkers the
            estimate rests on).
    """

    walker_index = numpy.unique(walkers, return_inverse=True)[1]
    num_walkers = walker_index.max() + 1
    if num_walkers < 2:
        raise RuntimeError(
            "Samples from a single walker: the variance of their mean cannot "
            "be estimated."
        )
    num_samples = walker_index.size
    counts = numpy.bincount(walker_index, minlength=num_walkers)
    rows = numpy.reshape(values, (-1, num_samples))
    walker_sums = numpy.stack(
        [
            numpy.bincount(walker_index, weights=row, minlength=num_walkers)
            for row in rows
        ]
    )
    mean = rows.mean(axis=1)
    residuals = walker_sums - counts * mean[:, None]
    variance = (
        num_walkers
        / (num_walkers - 1)
        * numpy.sum(residuals**2, axis=1)
        / num_samples**2
    )
    pooled = rows.var(axis=1, ddof=1)
    effective_size = numpy.full(mean.shape, float(num_samples))
    varies = pooled > 0
    effective_size[varies] = numpy.minimum(
        pooled[varies] / variance[varies], num_samples
    )
    shape = numpy.shape(values)[:-1]
    return BatchMean(
        mean.reshape(shape),
        variance.reshape(shape),
        effective_size.reshape(shape),
        num_samples**2 / numpy.sum(counts**2),
    )


def _get_needed_positions(num_parameters, config):
    """Return the distinct positions needed for each mixture component."""

    return config.bridge_samples_per_parameter * (
        num_parameters + num_parameters * (num_parameters + 1) // 2
    )


def get_max_components(points, config):
    """
    Return the most mixture components the samples can determine.

    What counts is the number of distinct positions (a walker repeats its
    position when a proposal is rejected), not the effective sample size: that
    says how well the walkers determine the mean, so walkers that stay in two
    separate parts of a region count as one sample each, however well they
    sample the part they are in. It left such regions with a single Gaussian,
    whose draws all missed both parts.

    Args:
        points(array):    The samples, one per row.

        config:    The command line configuration
            (``bridge_max_components`` and ``bridge_samples_per_parameter``).

    Returns:
        int:    ``config.bridge_max_components``, but at most the number of
            distinct positions / (``config.bridge_samples_per_parameter`` x
            the parameters of one component), and at least 1 (with a
            warning if even one Gaussian is not determined).
    """

    num_distinct = len(numpy.unique(points, axis=0))
    needed = _get_needed_positions(points.shape[1], config)
    if num_distinct < needed:
        _logger.warning(
            "%d distinct positions are fewer than the %.0f needed for one "
            "Gaussian (%g per parameter): fitting one anyway.",
            num_distinct,
            needed,
            config.bridge_samples_per_parameter,
        )
        return 1
    return min(config.bridge_max_components, int(num_distinct // needed))


def thin_positions(fit, max_components, config):
    """
    Return the positions a mixture is fitted to: every k-th step's.

    A long chain has far more positions than a mixture needs, and successive
    ones are nearly the same, so fitting to all of them takes long and gains
    little. The steps kept are the same for all walkers, with the largest k
    that leaves enough distinct positions for ``max_components`` components
    (TEC-164). A region that just reaches that number is not thinned.

    Args:
        fit(dict):    The samples: "positions", one per row, and the chain's
            step of each ("steps").

        max_components(int):    The most components to be fitted (see
            `get_max_components()`).

        config:    The command line configuration
            (``bridge_samples_per_parameter``).

    Returns:
        array:    The positions kept, one per row.
    """

    positions = fit["positions"]
    needed = max_components * _get_needed_positions(positions.shape[1], config)
    steps = fit["steps"] - fit["steps"].min()
    for thin in range(int(len(positions) // needed), 1, -1):
        kept = positions[steps % thin == 0]
        if len(kept) < needed:
            continue
        num_distinct = len(numpy.unique(kept, axis=0))
        if num_distinct >= needed:
            _logger.info(
                "Fitting to every %d-th step: %d of %d positions, %d "
                "distinct.",
                thin,
                len(kept),
                len(positions),
                num_distinct,
            )
            return kept
    return positions


def fit_reference_density(fit, held_out, rng, config):
    """
    Return a region's reference density, its components chosen on held-out
    samples.

    Mixtures of 1 to K_max components (full covariances, the best of
    ``config.bridge_mixture_inits`` initializations each) are fitted to
    ``fit``, with K_max set by the distinct positions among all its samples
    (see `get_max_components()`), and the fits done on thinned ones (see
    `thin_positions()`). The one with the highest median log-density at
    the held-out samples is used. The bridge only needs the density to overlap
    the region well, not to match all of its structure, and the median asks
    how well it covers a typical sample, whatever a few stuck walkers do
    (TEC-164). It only ranks the candidates: whether the best one overlaps
    enough shows in the draws.

    Args:
        fit(dict):    The samples to fit: "positions", one per row, and the
            chain's step of each ("steps").

        held_out(array):    The held-out samples, one per row.

        rng(numpy.random.Generator):    Seeds the fits.

        config:    The command line configuration (the ``bridge_*``
            options).

    Returns:
        ReferenceDensity:    The chosen density.
    """

    max_components = get_max_components(fit["positions"], config)
    fit_points = thin_positions(fit, max_components, config)
    candidates = [
        fit_mixture(
            fit_points, num_components, int(rng.integers(2**32)), config
        )
        for num_components in range(1, max_components + 1)
    ]
    scores = [
        numpy.median(candidate.log_density(held_out))
        for candidate in candidates
    ]
    chosen = candidates[numpy.argmax(scores)]
    _logger.info(
        "Median held-out log-density with 1 to %d components: %s. Using %d.",
        len(candidates),
        ", ".join(f"{score:.2f}" for score in scores),
        chosen.num_components,
    )
    return chosen


BridgeEstimate = namedtuple(
    "BridgeEstimate",
    [
        "log_evidence",
        "relative_error",
        "draw_variance",
        "sample_variance",
        "sample_effective_size",
        "effective_walkers",
    ],
)


def solve_bridge_equation(sample_log_ratios, draw_log_ratios, sample_weight):
    """
    Solve the optimal bridge's estimating equation for fixed weights.

    With r = q / g, s1 = ``sample_weight``, s2 = 1 - s1 and u = s2 Z, the
    optimal bridge 1 / (s1 q + s2 Z g) gives
    (s1 / s2) mean_i t(r_i) + mean_j t(r_j) = 1 with t(r) = u / (s1 r + u)
    = expit(log u - log s1 - log r), over samples i and draws j. Every t
    increases strictly with u, from 0 to 1 (always 1 for draws outside the
    region, r = 0), so the root is unique; it is found by Brent's method.

    Args:
        sample_log_ratios(array):    log q - log g at the samples (finite).

        draw_log_ratios(array):    log q - log g at the draws, -inf for draws
            outside the region; at least one finite.

        sample_weight(float):    s1, in (0, 1).

    Returns:
        (float, array, array):
            log u, t at each sample (proportional to the samples' bridge
            terms f2 = 1 / (s1 rho + s2), rho = r / Z), and 1 - t at each
            draw (proportional to the draws' terms f1 = rho / (s1 rho + s2)).
    """

    log_sample_weight = numpy.log(sample_weight)
    weight_ratio = sample_weight / (1.0 - sample_weight)

    def excess(log_u):
        """Return the estimating equation's left side minus its right."""

        return (
            weight_ratio
            * expit(log_u - log_sample_weight - sample_log_ratios).mean()
            + expit(log_u - log_sample_weight - draw_log_ratios).mean()
            - 1.0
        )

    finite = numpy.concatenate(
        [sample_log_ratios, draw_log_ratios[numpy.isfinite(draw_log_ratios)]]
    )
    log_u = brentq(
        excess,
        log_sample_weight + finite.min() - 50.0,
        log_sample_weight + finite.max() + 50.0,
        xtol=1e-12,
    )
    return (
        log_u,
        expit(log_u - log_sample_weight - sample_log_ratios),
        expit(log_sample_weight + draw_log_ratios - log_u),
    )


def _solve_with_size(samples, walkers, draws, sample_size):
    """
    Solve the bridge equation for a given effective size of the samples.

    Args:
        samples, walkers, draws:    See `estimate_log_evidence()`.

        sample_size(float):    The effective size setting the bridge's
            weights.

    Returns:
        ((float, array, array), BatchMean):
            The solution (see `solve_bridge_equation()`) and the mean of the
            samples' bridge terms.
    """

    solution = solve_bridge_equation(
        samples, draws, sample_size / (sample_size + draws.size)
    )
    return solution, get_batch_mean(solution[1], walkers)


def _find_effective_size(samples, walkers, draws, tolerance):
    """
    Return the effective size of the samples' bridge terms that gives itself.

    The size sets the bridge's weights, so it changes the bridge terms, whose
    effective size it should be. It is found by a bracketing search. Using
    each resulting size as the next one instead can jump back and forth
    forever: if some walkers stay where q / g is unusual, a larger size makes
    them dominate the terms, whose effective size is then small.

    There always is a solution: the resulting size is positive and at most
    the number of samples.

    Args:
        samples, walkers, draws, tolerance:    See `estimate_log_evidence()`.

    Returns:
        float:    The effective size.
    """

    def excess(log_size):
        """Return the log of the resulting size over the given one."""

        return (
            numpy.log(
                _solve_with_size(samples, walkers, draws, numpy.exp(log_size))[
                    1
                ].effective_size
            )
            - log_size
        )

    log_max_size = numpy.log(samples.size)
    if excess(log_max_size) >= 0:
        return float(samples.size)
    log_min_size = 0.0
    while excess(log_min_size) < 0:
        log_min_size -= 1.0
    return float(
        numpy.exp(brentq(excess, log_min_size, log_max_size, xtol=tolerance))
    )


def estimate_log_evidence(
    sample_log_ratios,
    walkers,
    draw_log_ratios,
    tolerance=1e-3,
):
    """
    Return a region's log evidence log Z by optimal bridge sampling.

    The samples' effective size n1 sets the bridge's weights s1 = n1 / (n1 +
    n2), s2 = n2 / (n1 + n2) for n2 draws. The optimal bridge calls for the
    effective size of the samples' bridge terms f2 at the solution, which
    itself depends on n1 (see `_find_effective_size()`).

    The relative error of Z (Fruhwirth-Schnatter 2004, with walker batch
    means in place of an autocorrelation time) is RE^2 = Var(f1) / (n2
    mean(f1)^2) + V(mean f2) / mean(f2)^2: the first term from the
    independent draws, the second from the samples (`get_batch_mean()`).
    The variance of log Z is RE^2.

    Args:
        sample_log_ratios(array):    log q - log g at the region's samples,
            with q the posterior the chain stored (unnormalized) and g the
            reference density.

        walkers(array):    The walker of each sample.

        draw_log_ratios(array):    log q - log g at independent draws from g,
            -inf for draws the region rule assigns to another region.

        tolerance(float):    The relative precision of n1.

    Returns:
        BridgeEstimate:
            ``log_evidence``, its ``relative_error`` (RE), the two terms of
            RE^2 (``draw_variance`` from the draws, which more draws reduce,
            and ``sample_variance`` from the samples), the samples' final
            effective size n1 (``sample_effective_size``), and the effective
            number of walkers they come from (``effective_walkers``, see
            `get_batch_mean()`).
    """

    if not numpy.isfinite(sample_log_ratios).all():
        raise RuntimeError(
            "log q - log g is not finite at every sample of the region."
        )
    if not numpy.isfinite(draw_log_ratios).any():
        raise RuntimeError(
            "No draw from the reference density lands in its region: the "
            "region's evidence cannot be estimated."
        )
    # Keeps log u near 0 (log q is ~2e5), so Brent's tolerance is absolute.
    shift = numpy.median(sample_log_ratios)
    samples = sample_log_ratios - shift
    draws = draw_log_ratios - shift
    sample_size = _find_effective_size(samples, walkers, draws, tolerance)
    (log_u, _, draw_terms), sample_mean = _solve_with_size(
        samples, walkers, draws, sample_size
    )
    variances = (
        draw_terms.var(ddof=1) / (draws.size * draw_terms.mean() ** 2),
        sample_mean.variance / sample_mean.mean**2,
    )
    return BridgeEstimate(
        log_u + shift + numpy.log1p(sample_size / draws.size),
        numpy.sqrt(sum(variances)),
        *variances,
        sample_size,
        sample_mean.effective_walkers,
    )


CrossFitEstimate = namedtuple(
    "CrossFitEstimate",
    ["log_evidence", "error_lower", "error_upper", "agreement", "halves"],
)


def get_fingerprint(fit, bridge, config):
    """
    Return what a stored reference density and its draws depend on.

    The samples it was fitted to and chosen on, the options of the fit, and
    how the number of components is limited and chosen (change the text if
    `get_max_components()` or `fit_reference_density()` change that). A
    stored density with another fingerprint is not used: the chain or the
    grouping changed since, or the fit did.
    """

    digest = sha1(b"distinct positions, thinned, held-out median log-density")
    for points in (fit["positions"], bridge["positions"]):
        digest.update(numpy.ascontiguousarray(points).tobytes())
    digest.update(
        repr(
            [
                getattr(config, name)
                for name in (
                    "bridge_max_components",
                    "bridge_mixture_inits",
                    "bridge_mixture_max_iterations",
                    "bridge_samples_per_parameter",
                )
            ]
        ).encode()
    )
    return digest.hexdigest()


def get_useful_draws(estimate):
    """
    Return how many useful draws one half's bridge estimate rests on.

    That is 1 / D for D the variance of log Z from the draws: with n draws and
    bridge terms f1 (see `solve_bridge_equation()`), n mean(f1)^2 / Var(f1). A
    reference density that hardly overlaps its region gives log Z far too low
    with a small error, and is recognized by its few useful draws (TEC-164).

    Args:
        estimate(BridgeEstimate):    See `estimate_log_evidence()`.

    Returns:
        float:    The number of useful draws.
    """

    if estimate.draw_variance == 0:
        return numpy.inf
    return float(1.0 / estimate.draw_variance)


def has_failed(estimate, config):
    """
    Return whether a region's bridge failed: a half with few useful draws.

    Args:
        estimate(CrossFitEstimate or None):    The region's estimate, None
            for a target with a single region (weight 1, nothing to fail).

        config:    The command line configuration
            (``bridge_min_useful_draws``).

    Returns:
        bool:    Whether either half has fewer useful draws than needed.
    """

    return estimate is not None and any(
        get_useful_draws(half) < config.bridge_min_useful_draws
        for half, _ in estimate.halves
    )


def _get_draw_log_ratios(density, evaluate_draws, store, config):
    """
    Return log q - log g at one half's draws, making the missing batches.

    Args:
        density(ReferenceDensity):    The half's density, saved in ``store``.

        evaluate_draws, store, config:    See `bridge_half()`.

    Returns:
        array:    The log ratio at each draw of all batches.
    """

    batches = store.load_batches()
    while len(batches) < store.num_batches:
        draws = density.draw(
            config.bridge_draws, store.get_rng("draws", len(batches))
        )
        batches.append(evaluate_draws(draws) - density.log_density(draws))
        store.save_batch(batches[-1])
    return numpy.concatenate(batches)


def bridge_half(fit, bridge, evaluate_draws, store, config):
    """
    Return one cross-fit half's bridge estimate of a region's log evidence.

    The reference density is fitted to ``fit`` (its number of components
    chosen on ``bridge``, see `fit_reference_density()`), and the bridge
    uses ``bridge``'s samples with draws from that density. If that gives
    fewer than ``config.bridge_min_useful_draws`` useful draws (see
    `get_useful_draws()`), it is repeated with one component more, up to the
    limit of `get_max_components()`. An estimate that still has too few is
    returned as it is: `has_failed()` recognizes it.

    The density and the draws are kept by ``store``, so a rerun reuses them
    and more batches of draws can be added later. A density fitted to other
    samples or with other options (see `get_fingerprint()`) is fitted again,
    with new draws.

    Args:
        fit(dict):    The samples the density is fitted to: their positions
            ("positions", one per row), the log-probabilities the chain
            stored there ("log_prob"), their walkers ("walkers") and the
            chain's step of each ("steps").

        bridge(dict):    The other walkers' samples, as ``fit``.

        evaluate_draws:    Called with draws (one per row), returns the
            posterior's log-probability at each, as the chain stored it,
            -inf where the region rule assigns the draw to another region.

        store:    Keeps this half's density and draws: ``load_density()``
            (given a fingerprint, the density or None), ``save_density()``
            (density and fingerprint; drops any draws), ``load_batches()``
            (log q - log g at the draws of each saved batch),
            ``save_batch()``, ``num_batches`` (how many batches to have)
            and ``get_rng()`` (given a purpose and a batch, the generator
            seeding it).

        config:    The command line configuration (the ``bridge_*``
            options; ``bridge_draws`` is the size of each batch).

    Returns:
        (BridgeEstimate, int):
            The estimate (`estimate_log_evidence()`) and the reference
            density's number of components.
    """

    fingerprint = get_fingerprint(fit, bridge, config)
    density = store.load_density(fingerprint)
    if density is None:
        density = fit_reference_density(
            fit,
            bridge["positions"],
            store.get_rng("fit", 0),
            config,
        )
        store.save_density(density, fingerprint)
    max_components = get_max_components(fit["positions"], config)
    while True:
        num_components = density.num_components
        draw_log_ratios = _get_draw_log_ratios(
            density, evaluate_draws, store, config
        )
        useful_draws = 0.0
        # Without any draw in the region there is no estimate: an error, once
        # no more components can be tried.
        if (
            numpy.isfinite(draw_log_ratios).any()
            or num_components >= max_components
        ):
            estimate = estimate_log_evidence(
                bridge["log_prob"] - density.log_density(bridge["positions"]),
                bridge["walkers"],
                draw_log_ratios,
            )
            useful_draws = get_useful_draws(estimate)
        if (
            useful_draws >= config.bridge_min_useful_draws
            or num_components >= max_components
        ):
            return estimate, num_components
        _logger.info(
            "Only %.1f useful draws with %d components: trying %d.",
            useful_draws,
            num_components,
            num_components + 1,
        )
        density = fit_mixture(
            thin_positions(fit, max_components, config),
            num_components + 1,
            int(store.get_rng("fit", num_components + 1).integers(2**32)),
            config,
        )
        store.save_density(density, fingerprint)


def cross_fit_log_evidence(region, evaluate_draws, store, config):
    """
    Return a region's log evidence, cross-fitted over two walker sets.

    The region's walkers are split at random into sets A and B. The bridge
    with B uses a density fitted to A, and the bridge with A one fitted to
    B (`bridge_half()`), so no density is evaluated on the samples it was
    fitted to. The two log evidences are averaged. Their errors are
    positively correlated (on toys rho ~ 0.15-0.25): each half's samples are
    bridged in one half and fitted to in the other. The correlation can only
    come through the samples, since the draws of the halves are independent.
    So the error of the average is bounded below by independent halves,
    variance (RE_A^2 + RE_B^2) / 4, and above by fully correlated sample
    terms with independent draw terms, variance (D_A + D_B) / 4 + ((sqrt(S_A)
    + sqrt(S_B)) / 2)^2, with D and S each half's draw and sample variance.

    Args:
        region(dict):    The region's samples: "positions", "log_prob",
            "walkers" and "steps", as in `bridge_half()`.

        evaluate_draws:    See `bridge_half()`.

        store:    Keeps the region's densities and draws: ``half()`` (given
            0 or 1, the store of the half whose density is fitted to set A
            or B, see `bridge_half()`) and ``get_rng()`` (given a purpose
            and 0, the generator splitting the walkers).

        config:    The command line configuration (the ``bridge_*``
            options).

    Returns:
        CrossFitEstimate:
            ``log_evidence``, the lower and upper bounds of its standard
            deviation (``error_lower``, ``error_upper``), the ``agreement``
            of the halves (their difference over its standard deviation for
            independent halves; values often well above 3 point to a biased
            estimate or a wrong error), and both ``halves`` (each as returned
            by `bridge_half()`).
    """

    walker_ids = numpy.unique(region["walkers"])
    if walker_ids.size < 4:
        raise RuntimeError(
            f"A region with {walker_ids.size} walkers cannot be cross-fitted: "
            "each half needs at least two."
        )
    in_first = numpy.isin(
        region["walkers"],
        store.get_rng("split", 0).permutation(walker_ids)[
            : walker_ids.size // 2
        ],
    )
    first, second = (
        {
            key: region[key][selection]
            for key in ("positions", "log_prob", "walkers", "steps")
        }
        for selection in (in_first, ~in_first)
    )
    halves = [
        bridge_half(first, second, evaluate_draws, store.half(0), config),
        bridge_half(second, first, evaluate_draws, store.half(1), config),
    ]
    for (estimate, num_components), name in zip(halves, "BA"):
        _logger.info(
            "Bridge with walker set %s (%d components): log Z %.4f +- %.4f, "
            "effective size %.0f, effective walkers %.1f.",
            name,
            num_components,
            estimate.log_evidence,
            estimate.relative_error,
            estimate.sample_effective_size,
            estimate.effective_walkers,
        )
    log_evidences = numpy.array(
        [estimate.log_evidence for estimate, _ in halves]
    )
    combined_variance = sum(
        estimate.relative_error**2 for estimate, _ in halves
    )
    sample_error = sum(
        numpy.sqrt(estimate.sample_variance) for estimate, _ in halves
    )
    return CrossFitEstimate(
        log_evidences.mean(),
        numpy.sqrt(combined_variance) / 2.0,
        numpy.sqrt(
            sum(estimate.draw_variance for estimate, _ in halves)
            + sample_error**2
        )
        / 2.0,
        abs(log_evidences[0] - log_evidences[1])
        / numpy.sqrt(combined_variance),
        halves,
    )
