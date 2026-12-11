import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from feature_selection_summary_plot import (ALL_FEATURE_TYPES, FEATURE_TYPE_COLORS,
                                            FEATURE_TYPE_PARAMS, LOGREG_DIR,
                                            SIGMA_THRESHOLD, folds_label)
from qcnico.plt_utils import setup_tex

AVERAGE_OVER_FOLDS = False  # if True, each model's fit coefficients are averaged over its CV folds (one value per feature combination) before plotting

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


def best_score_vs_model_size(feature_types=ALL_FEATURE_TYPES, plt_objs=None):
    """Plots the best LOOCV score vs. # of features. If `separate`, each feature type gets
    its own subplot (shared x and y axes); otherwise all share a single axes."""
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

def average_fit_coefs_over_folds(fit_coefs_df):
    """Collapses a `fit_coefs_dataframe` from one row per (model, fold, feature) to one row per (model, feature),
    i.e. for a given feature combination, by averaging the fit coefficients and normalized fit weights over CV folds."""
    return fit_coefs_df.groupby(
        ['model_index', 'feature_name', 'feature_kind'], as_index=False
    )[['fit_coefficient', 'normalized_fit_weight']].mean()


def subset_ordered(fit_coefs_df, feature_names):
    """Subset of `fit_coefs_df` restricted to `feature_names`, with rows ordered to follow that list (used to control
    plotting order along the category axis)."""
    sub = fit_coefs_df[fit_coefs_df['feature_name'].isin(feature_names)].copy()
    sub['feature_name'] = pd.Categorical(sub['feature_name'], categories=feature_names, ordered=True)
    return sub.sort_values('feature_name')


def raincloud_plot_long_form(data_frame, y='fit_coefficient', color_violin='#EC1557', color_dots='black',
                              half_width=0.4, jitter=None, ax=None, xlabel=None, ylabel=None, title=None, show=True):
    """Horizontal, one-sided (half-violin + jittered strip) distribution plot: one row per feature.
    Each row's half-violin sits above the category line, and the individual (jittered) observations
    are scattered below it, so the two never overlap (a 'raincloud' plot)."""
    features = list(data_frame['feature_name'].unique())
    n = len(features)
    positions = np.arange(n)
    groups = [data_frame.loc[data_frame['feature_name'] == f, y].values for f in features]

    if jitter is None:
        jitter = half_width

    if ax is None:
        fig, ax = plt.subplots()

    # Half-violins (upper half of each row)
    vp = ax.violinplot(groups, positions=positions, vert=False, widths=2 * half_width,
                        showextrema=False, showmedians=False)
    for body, pos in zip(vp['bodies'], positions):
        body.set_facecolor(color_violin)
        body.set_edgecolor('none')
        body.set_alpha(0.8)
        verts = body.get_paths()[0].vertices
        verts[:, 1] = np.clip(verts[:, 1], -np.inf, pos)  # keep only the half above the category line (y-axis is inverted)

    # Individual observations, jittered below the category line
    rng = np.random.default_rng(0)
    for pos, vals in zip(positions, groups):
        y_jit = pos + rng.uniform(0, jitter, size=len(vals))
        ax.scatter(vals, y_jit, color=color_dots, s=3, alpha=0.6, lw=0)

    ax.axvline(x=0, ls='--', c='k', alpha=0.6, lw=0.8)
    ax.set_yticks(positions, labels=features)
    ax.invert_yaxis()

    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if show:
        plt.show()


setup_tex(fontsize=25)
fig, axs = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={'width_ratios': [1, 1.5]}, dpi=300)

fig, axs[0], _ = best_score_vs_model_size(plt_objs=(fig, axs[0]))

logreg_mixed = LogRegModelsNFeatures('mixed')
feature_names = get_feature_names('mixed')

fit_coefs_df = logreg_mixed.fit_coefs_dataframe()
if AVERAGE_OVER_FOLDS:
    fit_coefs_df = average_fit_coefs_over_folds(fit_coefs_df)


n_most_common = 10
common_ifeatures = [c[0] for c in logreg_mixed.feature_counter.most_common(n_most_common)]
common_feature_names = [feature_names[i] for i in common_ifeatures]
df_common = subset_ordered(fit_coefs_df, common_feature_names)

raincloud_plot_long_form(df_common,
                         xlabel='Fit coefficient $\\theta_j$',
                         ylabel='',
                         title='',
                         ax=axs[1],
                         half_width=0.8,
                         jitter=0.2,
                         show=False)
axs[1].tick_params(axis='y', labelsize=21)

fig.tight_layout()
plt.savefig('ye_horizontal.png')
plt.show()
