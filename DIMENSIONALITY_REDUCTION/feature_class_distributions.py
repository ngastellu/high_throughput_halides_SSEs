import argparse
import numpy as np
import matplotlib.pyplot as plt
from logreg_models_n_features import get_feature_names
from shap_distributions import load_features, SIGMA_THRESHOLD
from qcnico.plt_utils import setup_tex

"""Plots the distribution of a given feature's values for materials in class 1 (sigma > threshold) and class 0 (sigma <= threshold).

Compositional features are zero for most materials (the element is absent), so for features with zeros the figure has two panels:
    (a) the fraction of materials of each class that have a nonzero value (i.e. contain the element);
    (b) the distribution of the nonzero values in each class.
Features with no zeros (e.g. structural features) get a single histogram.
"""

CLASS_COLORS = {0: '#2C7FB8', 1: '#EC1557'}


def feature_values(feature_name, sigma_threshold=SIGMA_THRESHOLD):
    """Returns the values of `feature_name` for every material, and the class labels."""
    for feature_type in ['structural', 'compositional']:
        names = get_feature_names(feature_type)
        if feature_name in names:
            X, y = load_features(feature_type, sigma_threshold)
            return X[:, names.index(feature_name)], y
    raise ValueError(f'Unrecognized feature: {feature_name}')


def plot_class_histograms(x, y, ax, bins=20, xlabel=None):
    edges = np.histogram_bin_edges(x, bins=bins)
    for c in [0, 1]:
        xc = x[y == c]
        if xc.size == 0:
            continue
        ax.hist(xc, bins=edges, color=CLASS_COLORS[c], alpha=0.6, label=f'class {c} ($N = {xc.size}$)')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Number of materials')
    ax.legend()


def plot_feature_class_distributions(feature_name, sigma_threshold=SIGMA_THRESHOLD, bins=20, show=True):
    x, y = feature_values(feature_name, sigma_threshold)
    xlabel = f'{feature_name}'

    if not np.any(x == 0):
        fig, ax = plt.subplots()
        plot_class_histograms(x, y, ax, bins=bins, xlabel=xlabel)
        ax.set_title(f'{feature_name} by class ($\\sigma_{{\\mathrm{{th}}}} = {sigma_threshold:g}$ mS/cm)')
        if show:
            plt.show()
        return fig

    fig, (ax_frac, ax_hist) = plt.subplots(1, 2, gridspec_kw={'width_ratios': [1, 3]})

    # (a) Fraction of each class with a nonzero value
    for c in [0, 1]:
        nonzero = x[y == c] > 0
        ax_frac.bar(c, nonzero.mean(), color=CLASS_COLORS[c], width=0.6)
        ax_frac.text(c, nonzero.mean(), f'{nonzero.sum()}/{nonzero.size}', ha='center', va='bottom')
    ax_frac.set_xticks([0, 1], labels=['class 0', 'class 1'])
    ax_frac.set_ylim(0, 1.12) # headroom for the count labels
    ax_frac.set_yticks(np.linspace(0, 1, 6))
    ax_frac.set_ylabel(f'Fraction of materials with {feature_name} $> 0$')

    # (b) Distribution of nonzero values
    mask = x > 0
    plot_class_histograms(x[mask], y[mask], ax_hist, bins=bins, xlabel=f'{xlabel} (nonzero values only)')
    for c in [0, 1]:
        if not np.any(mask & (y == c)):
            ax_hist.text(0.98, 0.95 - 0.07 * c, f'class {c}: no materials with {feature_name} $> 0$', transform=ax_hist.transAxes,
                         ha='right', va='top', color=CLASS_COLORS[c])

    fig.suptitle(f'{feature_name} by class ($\\sigma_{{\\mathrm{{th}}}} = {sigma_threshold:g}$ mS/cm)')
    if show:
        plt.show()
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feature', nargs='?', default='nCa', help='Name of the feature to plot (default: nCa).')
    parser.add_argument('-s', '--sigma-threshold', type=float, default=SIGMA_THRESHOLD, help='Class threshold, in mS/cm.')
    parser.add_argument('-b', '--bins', type=int, default=20)
    args = parser.parse_args()

    setup_tex()
    plot_feature_class_distributions(args.feature, sigma_threshold=args.sigma_threshold, bins=args.bins)
