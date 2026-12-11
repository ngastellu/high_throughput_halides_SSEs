import numpy as np
import matplotlib.pyplot as plt
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from feature_selection_summary_plot import (ALL_FEATURE_TYPES, FEATURE_TYPE_COLORS,
                                            LOGREG_DIR, SIGMA_THRESHOLD, folds_label)
from shap_distributions import load_features, plot_beeswarm
from shap_beeswarm_top_features import pooled_shap_values
from shap_cmap import red_blue
from qcnico.plt_utils import setup_tex

N_MOST_COMMON = 10  # number of most-used features (across top-scoring mixed models) to show in the beeswarm


def best_scores(feature_type):
    """Returns (nfeatures_list, best LOOCV score for each model size)."""
    from feature_selection_summary_plot import FEATURE_TYPE_PARAMS
    params = FEATURE_TYPE_PARAMS[feature_type]
    nfeatures_list = params['nfeatures_list']
    top_scores = np.zeros(len(nfeatures_list))
    for k, n in enumerate(nfeatures_list):
        model_dir = (LOGREG_DIR / feature_type / f'sigma_threshold_{SIGMA_THRESHOLD}'
                     / f'{n}_features{params["stdized_lbl"]}' / folds_label)
        top_scores[k] = np.load(model_dir / 'all_scores.npy')[:, 1].max()
    return nfeatures_list, top_scores


def best_score_vs_model_size(feature_types=ALL_FEATURE_TYPES, plt_objs=None):
    """Plots the best LOOCV score vs. # of features."""
    if plt_objs is None:
        fig, ax = plt.subplots()
    else:
        fig, ax = plt_objs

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
    return fig, axs, results


setup_tex(fontsize=25)
fig, axs = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw={'width_ratios': [1, 1.2]}, dpi=300)
fig.subplots_adjust(top=0.85 )

fig, axs[0], _ = best_score_vs_model_size(plt_objs=(fig, axs[0]))

logreg_mixed = LogRegModelsNFeatures('mixed')
feature_names = get_feature_names('mixed')
X, y = load_features('mixed')

# SHAP values of every sample, for every feature, averaged over CV folds and over the distinct top
# models that use that feature (NaN for features used by no top model).
phi, frac_models = pooled_shap_values(logreg_mixed, X)

# common_ifeatures = [c[0] for c in logreg_mixed.feature_counter.most_common(N_MOST_COMMON)]

# plot_beeswarm(phi, X, feature_names, common_ifeatures, ax=axs[1], cmap=red_blue, show=False)
names_dict = {fn: k for k, fn in enumerate(feature_names)}
order_names = ['nCa', 'nCl', 'nF', 'nLi', 'SDLC', 'nZr', 'PF', 'AFC', 'nBr', 'nIn']
order_plot = [names_dict[fn] for fn in order_names]

plot_beeswarm(phi, X, feature_names, order_plot, ax=axs[1], cmap=red_blue, dotsize=15, show=False)

axs[1].set_title('')
axs[1].tick_params(axis='y', labelsize=21)

fig.tight_layout()
plt.savefig('ye_shap.png')
plt.show()
