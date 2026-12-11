import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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
    # plt.rcParams.update({"font.size": 35})
    # fig.subplots_adjust(left=0.15,bottom=0.127,right=0.865,top=0.975)
    
    if plt_objs is None:
        fig, ax = plt.subplots()
    else:
        fig, ax = plt_objs

    axs = [ax] * len(feature_types)
    # setup_tex(fontsize=35)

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
    # fig.tight_layout()
    return fig, axs, results

def average_fit_coefs_over_folds(fit_coefs_df):
    """Collapses a `fit_coefs_dataframe` from one row per (model, fold, feature) to one row per (model, feature),
    i.e. for a given feature combination, by averaging the fit coefficients and normalized fit weights over CV folds."""
    return fit_coefs_df.groupby(
        ['model_index', 'feature_name', 'feature_kind'], as_index=False
    )[['fit_coefficient', 'normalized_fit_weight']].mean()


def subset_ordered(fit_coefs_df, feature_names):
    """Subset of `fit_coefs_df` restricted to `feature_names`, with rows ordered to follow that list (used to control
    plotting order along the x-axis)."""
    sub = fit_coefs_df[fit_coefs_df['feature_name'].isin(feature_names)].copy()
    sub['feature_name'] = pd.Categorical(sub['feature_name'], categories=feature_names, ordered=True)
    return sub.sort_values('feature_name')


def fiddle_plot_long_form(data_frame, y='fit_coefficient', color_violin='#EC1557', color_dots='black', jitter=0.01, ax=None, xlabel=None, ylabel=None, title=None, show=True):
    features = data_frame['feature_name'].unique()

    if ax is None:
        fig, ax = plt.subplots()

    # Violin distributions
    sns.violinplot(
        data=data_frame,
        x='feature_name',
        y=y,
        order=features,
        color=color_violin,
        inner=None,
        cut=0,
        ax=ax,
        width=1.5
    )

    # Individual observations
    sns.stripplot(
        data=data_frame,
        x='feature_name',
        y=y,
        order=features,
        color=color_dots,
        size=2,
        alpha=0.7,
        jitter=jitter,
        ax=ax,
    )

    ax.axhline(y=0,xmin=0,xmax=1,ls='--',c='k',alpha=0.6,lw=0.8)

    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if show:
        plt.show()


setup_tex(fontsize=25)
fig, axs = plt.subplots(1,2, figsize=(16,6), gridspec_kw={'width_ratios': [1, 1.5]}, dpi=300)

fig, axs[0], _ = best_score_vs_model_size(plt_objs=(fig,axs[0]))

logreg_mixed = LogRegModelsNFeatures('mixed')
feature_names = get_feature_names('mixed')

fit_coefs_df = logreg_mixed.fit_coefs_dataframe()
if AVERAGE_OVER_FOLDS:
    fit_coefs_df = average_fit_coefs_over_folds(fit_coefs_df)


n_most_common = 10
common_ifeatures = [c[0] for c in logreg_mixed.feature_counter.most_common(n_most_common)]
common_feature_names = [feature_names[i] for i in common_ifeatures]
df_common = subset_ordered(fit_coefs_df, common_feature_names)

fiddle_plot_long_form(df_common,
                      xlabel='Feature $j$',
                      ylabel='Fit coefficient $\\theta_j$',
                      title='',
                      ax=axs[1],
                      show=False)#,
                      #color_violin=clr_mixed)
                    #   title='Features common to all top-scoring mixed feature models')
axs[1].tick_params(axis='x', labelsize=21)

fig.tight_layout()
plt.savefig('ye.png')
plt.show()