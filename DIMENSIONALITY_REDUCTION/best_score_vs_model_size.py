
import sys
import numpy as np
from qcnico.plt_utils import setup_tex
import matplotlib.pyplot as plt
from feature_selection_summary_plot import (ALL_FEATURE_TYPES, FEATURE_TYPE_COLORS,
                                            FEATURE_TYPE_PARAMS, LOGREG_DIR,
                                            SIGMA_THRESHOLD, folds_label)
from qcnico.plt_utils import setup_tex


def best_scores(feature_type):
    """Returns (nfeatures_list, best LOOCV score for each model size)."""
    params = FEATURE_TYPE_PARAMS[feature_type]
    nfeatures_list = params['nfeatures_list']
    top_scores = np.zeros(len(nfeatures_list))
    for k, n in enumerate(nfeatures_list):
        model_dir = (LOGREG_DIR / feature_type / f'sigma_threshold_{SIGMA_THRESHOLD}'
                     / f'{n}_features{params["stdized_lbl"]}' / folds_label)
        top_scores[k] = np.load(model_dir / 'all_scores.npy')[:, 1].max()
    return nfeatures_list, top_scores


def best_score_vs_model_size(feature_types=ALL_FEATURE_TYPES, separate=False):
    """Plots the best LOOCV score vs. # of features. If `separate`, each feature type gets
    its own subplot (shared x and y axes); otherwise all share a single axes."""
    setup_tex(fontsize=30)
    plt.rcParams.update({"font.size": 30})
    fig.subplots_adjust(left=0.15,bottom=0.127,right=0.865,top=0.975)
    if separate:
        fig, axs = plt.subplots(len(feature_types), 1, sharex=True, sharey=True,
                                squeeze=False, figsize=(6, 3 * len(feature_types)))
        axs = axs[:, 0]
    else:
        fig, ax = plt.subplots()
        axs = [ax] * len(feature_types)

    results = {}
    for ax, feature_type in zip(axs, feature_types):
        nfeatures_list, top_scores = best_scores(feature_type)
        results[feature_type] = (nfeatures_list, top_scores)
        ax.plot(nfeatures_list, top_scores, 'o-', c=FEATURE_TYPE_COLORS[feature_type],
                alpha=0.7, label=feature_type)
        i = top_scores.argmax()
        print(f'{feature_type} --> {nfeatures_list[i]} features ; top score = {top_scores[i]}')

    max_n = max(n[-1] for n, _ in results.values())
    axs[0].set_xticks(np.arange(1, max_n + 1, 2))
    axs[0].set_ylim([0.6, 1])
    for ax in set(axs):
        ax.set_ylabel('LOOCV score')
        ax.legend()
    axs[-1].set_xlabel('\# of features')
    fig.tight_layout()
    return fig, axs, results


if __name__ == '__main__':
    args = sys.argv[1:]
    separate = '--separate' in args
    feature_types = [a for a in args if a != '--separate'] or ALL_FEATURE_TYPES
    fig, axs, results = best_score_vs_model_size(feature_types, separate=separate)
    plt.show()
