import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from qcnico.plt_utils import setup_tex

AVERAGE_OVER_FOLDS = False  # if True, each model's fit coefficients are averaged over its CV folds (one value per feature combination) before plotting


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


logreg_mixed = LogRegModelsNFeatures('mixed')
feature_names = get_feature_names('mixed')

fit_coefs_df = logreg_mixed.fit_coefs_dataframe()
if AVERAGE_OVER_FOLDS:
    fit_coefs_df = average_fit_coefs_over_folds(fit_coefs_df)

setup_tex(fontsize=35)
clr_mixed = sns.color_palette("husl",3)[-1]

n_most_common = 10
common_ifeatures = [c[0] for c in logreg_mixed.feature_counter.most_common(n_most_common)]
common_feature_names = [feature_names[i] for i in common_ifeatures]
df_common = subset_ordered(fit_coefs_df, common_feature_names)

fiddle_plot_long_form(df_common,
                      xlabel='Feature $j$',
                      ylabel='Fit coefficient $\\theta_j$',
                      title='')#,
                      #color_violin=clr_mixed)
                    #   title='Features common to all top-scoring mixed feature models')

if 'nZr' in common_feature_names:
    nzr_count = logreg_mixed.feature_counter[feature_names.index('nZr')]
    print(f'{nzr_count} models have nZr in the feature set')
else:
    print(f'No model have nZr in the feature set')


nfeatures_to_plot = 4
min_avg_magnitude_stt = 0.1
min_avg_magnitude_comp = 0.1


n_comp_features = 0
n_stt_features = 0
stt_feature_names_kept = []
comp_feature_names_kept = []

for ifeature, count in logreg_mixed.feature_counter.most_common():
    feature_name = feature_names[ifeature]
    feature_coefs = fit_coefs_df.loc[fit_coefs_df['feature_name'] == feature_name, 'fit_coefficient'].to_numpy()
    avg_coef = np.mean(feature_coefs)

    if ifeature < 20:
        if n_stt_features < nfeatures_to_plot:
            if np.abs(avg_coef) > min_avg_magnitude_stt:
                stt_feature_names_kept.append(feature_name)
                n_stt_features += 1
            else:
                print(f'Skipping {feature_name} --> {avg_coef}')
    else:
        if n_comp_features < nfeatures_to_plot:
            if np.abs(avg_coef) > min_avg_magnitude_comp:
                comp_feature_names_kept.append(feature_name)
                n_comp_features += 1
            else:
                print(f'Skipping {feature_name} --> {avg_coef}')


df_stt = subset_ordered(fit_coefs_df, stt_feature_names_kept)
fiddle_plot_long_form(df_stt,
                      xlabel='Feature $f$',
                      ylabel='Fit coefficient $\\theta_j$',
                      title='Most common structural features used in top-scoring models')

df_comp = subset_ordered(fit_coefs_df, comp_feature_names_kept)
fiddle_plot_long_form(df_comp, xlabel='Feature $f$',
                      ylabel='Fit coefficient $\\theta_j$',
                      title='Most common compositional features used in top-scoring models')
