"""
Check a release against the post-processing it was drawn from.

Kept as simple as possible, so that problems are easy to spot (TEC-156
comments of 2026-12-05):

* For each quantile reviewed in post-processing (value x_q at level q), the
  fraction of released samples at or below x_q, F_release(x_q):

    * minus q, plotted against the convergence limit on the reviewed
      quantiles' errors: a check independent of how the release and the
      reference below choose their samples;

    * minus the reference's fraction F_reference(x_q): a sanity check that
      the release has no bug; it must be within 5 sqrt(q (1 - q) / N) for N
      released samples (5 sigma: TEC-156 comment of 2026-12-06).

* A CDF plot per released parameter: the release's sorted values against
  evenly spaced probabilities, over the reference CDF.

The reference is all the samples the release was drawn from: each region's
samples from its start, each weighted by its region's weight over the
region's number of samples.
"""

import numpy
from matplotlib import pyplot
from matplotlib.backends.backend_pdf import PdfPages
from general_purpose_python_modules import ensure_directory

from group_convergence import get_quantities
from sample_params import SampleParams, param_units


def get_reference_cdf(region_samples, weights, index):
    """
    Return the reference CDF of one parameter.

    Args:
        region_samples(dict):    Each region's samples: (blobs, log_prob), the
            blobs of shape (samples, parameters).

        weights(dict):    Each region's weight.

        index(int):    The parameter's column in the blobs.

    Returns:
        (array, array):    The sorted values of all regions' samples, and the
        CDF at each: the cumulative sum of the samples' weights (region weight
        over the region's number of samples), divided by its total.
    """

    values = numpy.concatenate(
        [blobs[:, index] for blobs, _ in region_samples.values()]
    )
    sample_weights = numpy.concatenate(
        [
            numpy.full(blobs.shape[0], weights[region] / blobs.shape[0])
            for region, (blobs, _) in region_samples.items()
        ]
    )
    order = numpy.argsort(values)
    cumulative = numpy.cumsum(sample_weights[order])
    return values[order], cumulative / cumulative[-1]


def check_quantiles(quantiles, reference, released, num_sigma=5.0):
    """
    Return how far the release is from each reviewed quantile.

    Args:
        quantiles([tuple]):    The reviewed quantiles (see
            `postprocess_results.read_results()`): quantity, level, value,
            then other columns.

        reference((dict, dict)):    Each region's samples and weight (see
            `get_reference_cdf()`).

        released((array, array)):    The released samples, shape (samples,
            parameters), and their log-probabilities.

        num_sigma(float):    The limit in units of the release's sampling
            noise: 5 keeps false alarms rare over all the quantiles of all
            the releases (about 27000 tests; TEC-156 comment of 2026-12-06).

    Returns:
        [(str, float, float, float, float)]:    For each quantile: quantity,
        level q, F_release(x_q) - q, F_release(x_q) - F_reference(x_q), and
        the limit on the latter, ``num_sigma`` sqrt(q (1 - q) / N).
    """

    region_samples, weights = reference
    reference_quantities = {
        region: get_quantities(*samples)
        for region, samples in region_samples.items()
    }
    released_quantities = get_quantities(*released)
    num_samples = released[1].size
    rows = []
    for quantity, level, value, *_ in quantiles:
        released_fraction = float(
            numpy.mean(released_quantities[quantity] <= value)
        )
        reference_fraction = sum(
            weights[region] * numpy.mean(quantities[quantity] <= value)
            for region, quantities in reference_quantities.items()
        ) / sum(weights.values())
        rows.append(
            (
                quantity,
                level,
                released_fraction - level,
                released_fraction - float(reference_fraction),
                num_sigma * numpy.sqrt(level * (1.0 - level) / num_samples),
            )
        )
    return rows


def plot_level_deviations(pdf, title, deviations, max_error):
    """
    Add the page of F_release(x_q) - q of each reviewed quantile.

    Args:
        pdf(PdfPages):    The check file.

        title(str):    The page's title.

        deviations([tuple]):    See `check_quantiles()`.

        max_error(float):    The convergence limit on the reviewed quantiles'
            errors: the band drawn around 0.
    """

    quantities = list(dict.fromkeys(row[0] for row in deviations))
    levels = sorted({row[1] for row in deviations})
    figure, axis = pyplot.subplots(figsize=(12, 5))
    axis.axhspan(
        -max_error, max_error, color="0.85", label=f"$\\pm${max_error:g}"
    )
    axis.axhline(0.0, color="black", linewidth=0.5)
    for offset, level in zip(numpy.linspace(-0.2, 0.2, len(levels)), levels):
        rows = [row for row in deviations if row[1] == level]
        axis.plot(
            [quantities.index(row[0]) + offset for row in rows],
            [row[2] for row in rows],
            "o",
            label=f"q = {level:g}",
        )
    axis.set_xticks(range(len(quantities)), quantities, rotation=30, ha="right")
    axis.set_ylabel("$F_{release}(x_q) - q$")
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    figure.suptitle(title)
    figure.tight_layout()
    pdf.savefig(figure)
    pyplot.close(figure)


def plot_cdfs(pdf, title, reference, released_blobs):
    """
    Add the CDF plot of each released parameter, 9 per page.

    Args:
        pdf(PdfPages):    The check file.

        title(str):    The title of each page.

        reference((dict, dict)):    Each region's samples and weight (see
            `get_reference_cdf()`).

        released_blobs(array):    The released samples, shape (samples,
            parameters).
    """

    names = SampleParams._fields
    for first in range(0, len(names), 9):
        figure, axes = pyplot.subplots(3, 3, figsize=(12, 12))
        for axis in axes.flat[len(names) - first :]:
            axis.set_visible(False)
        for axis, index in zip(axes.flat, range(first, len(names))):
            axis.plot(
                *get_reference_cdf(*reference, index),
                label="post-processing samples",
                rasterized=True,
            )
            axis.plot(
                numpy.sort(released_blobs[:, index]),
                numpy.linspace(0.0, 1.0, released_blobs.shape[0]),
                linestyle="--",
                label="release",
                rasterized=True,
            )
            # Full tick values: an offset text would overlap the label.
            axis.ticklabel_format(axis="x", useOffset=False)
            axis.tick_params(axis="x", labelrotation=30)
            unit = str(param_units[names[index]])
            axis.set_xlabel(names[index] + (f" [{unit}]" if unit else ""))
            axis.set_ylabel("CDF")
        # One legend below the panels: inside one it would hide its curve.
        figure.legend(
            *axes.flat[0].get_legend_handles_labels(),
            loc="lower center",
            ncol=2,
        )
        figure.suptitle(title)
        figure.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
        pdf.savefig(figure)
        pyplot.close(figure)


def write_check(fname, title, reference, released_blobs, deviations):
    """
    Write the check file: the deviations' page, then the CDF pages.

    Args:
        fname(str):    The PDF file to create.

        title(str):    The pages' title.

        reference((dict, dict, float)):    Each region's samples and weight
            (see `get_reference_cdf()`), and the convergence limit on the
            reviewed quantiles' errors.

        released_blobs(array):    The released samples.

        deviations([tuple]):    See `check_quantiles()`.
    """

    ensure_directory(fname)
    with PdfPages(fname) as pdf:
        plot_level_deviations(pdf, title, deviations, reference[2])
        plot_cdfs(pdf, title, reference[:2], released_blobs)
