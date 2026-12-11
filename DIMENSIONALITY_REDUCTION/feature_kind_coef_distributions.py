from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names, feature_kind
from shap_distributions import load_features, linear_shap_values
from qcnico.plt_utils import setup_tex


def fiddle_plot_long_form(data_frame, y='normalized_fit_weight', color_violin='#EC1557', color_dots='black', jitter=0.01, ax=None, xlabel=None, ylabel=None, title=None, show=True):

    features = data_frame['feature_name'].unique()  # plotting order = order of first appearance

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

    ax.axhline(y=0, xmin=0, xmax=1, ls='--', c='k', alpha=0.6, lw=0.8)

    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if show:
        plt.show()


def mean_abs_shap_per_kind(logreg, background='train'):
    """DataFrame with one row per feature kind: the mean |SHAP| (log-odds units) of the summed, fold-averaged SHAP values of all the
    features of that kind in a model, averaged over samples (the per-sample sum accounts for cancellations within the group),
    then averaged over the top models that use that kind (`n_models`)."""
    feature_names = get_feature_names(logreg.feature_type)
    X, _ = load_features(logreg.feature_type)
    per_model = {}  # kind -> list of mean |SHAP| of that kind, one per model using it
    for imodel, features in zip(logreg.model_inds, logreg.feature_sets):
        models = joblib.load(logreg.datadir / f'model-{imodel}' / 'models.joblib')
        phi = linear_shap_values(models, X[:, features], background=background).mean(axis=0)  # (n_samples, n_features)
        kinds = np.array([feature_kind(feature_names[f]) for f in features])
        for k in np.unique(kinds):
            per_model.setdefault(k, []).append(np.abs(phi[:, kinds == k].sum(axis=1)).mean())
    return pd.DataFrame({
        'feature_kind': list(per_model),
        'mean_abs_shap': [np.mean(v) for v in per_model.values()],
        'std_across_models': [np.std(v) for v in per_model.values()],
        'n_models': [len(v) for v in per_model.values()],
    }).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)


def shap_dataframe_for_features(logreg, feature_names_to_keep, background='train'):
    """Long-form DataFrame with one row per (model, sample, feature), giving the fold-averaged SHAP value (log-odds) of each of the
    requested features in every top model that uses it. Rows are sorted by decreasing mean |SHAP| of the feature."""
    feature_names = get_feature_names(logreg.feature_type)
    X, _ = load_features(logreg.feature_type)
    rows = []
    for imodel, features in zip(logreg.model_inds, logreg.feature_sets):
        names = [feature_names[f] for f in features]
        keep = [i for i, fn in enumerate(names) if fn in feature_names_to_keep]
        if not keep:
            continue
        models = joblib.load(logreg.datadir / f'model-{imodel}' / 'models.joblib')
        phi = linear_shap_values(models, X[:, features], background=background).mean(axis=0)  # (n_samples, n_features)
        for i in keep:
            rows.append(pd.DataFrame({'model_index': imodel, 'sample_index': np.arange(phi.shape[0]),
                                      'feature_name': names[i], 'shap_value': phi[:, i]}))
    df_shap = pd.concat(rows, ignore_index=True)
    order = df_shap.assign(a=df_shap['shap_value'].abs()).groupby('feature_name')['a'].mean().sort_values(ascending=False).index
    return df_shap.set_index('feature_name').loc[order].reset_index()


# --- User-specified parameters ---
feature_type = 'mixed'     # 'structural', 'compositional', or 'mixed'
kind = 'halide_comp'     # feature kind to plot, as returned by `feature_kind` in logreg_models_n_features.py; or 'top' for the `n_top` features used by the most distinct models, whatever their kind
n_top = 10                 # number of features to plot when kind == 'top'
min_frac_models = 0.0      # features used by a smaller fraction of distinct models are not plotted


logreg = LogRegModelsNFeatures(feature_type)
df = logreg.fit_coefs_dataframe()

# Distinct models, characterized by their feature combination (several model indices may share one)
combos = set(df.groupby('model_index')['feature_name'].agg(frozenset))

if kind == 'top':
    n_models_per_feature = Counter(fn for combo in combos for fn in combo)
    top_features = [fn for fn, _ in n_models_per_feature.most_common(n_top)]
    df_kind = df[df['feature_name'].isin(top_features)]
else:
    df_kind = df[df['feature_kind'] == kind]

if df_kind.empty:
    raise ValueError(f'No features of kind "{kind}" found among the top-scoring {feature_type} models.')

print(f'Number of distinct models (feature combinations) using each "{kind}" feature:')
kept_features = []
for fn in df_kind['feature_name'].unique():
    n_models = sum(fn in combo for combo in combos)
    print(f'  {fn}: {n_models} (out of {len(combos)} distinct models)')
    if n_models / len(combos) >= min_frac_models:
        kept_features.append(fn)

if not kept_features:
    raise ValueError(f'No "{kind}" feature appears in at least a fraction {min_frac_models} of distinct models.')

df_plot = df_kind[df_kind['feature_name'].isin(kept_features)]

print(f'\nMean |SHAP| per feature kind in top-scoring {feature_type} models:')
print(mean_abs_shap_per_kind(logreg).to_string())

setup_tex()

fiddle_plot_long_form(
    df_plot,
    xlabel='Feature $f$',
    ylabel='Fit coefficient $\\theta_f$',
    title=f'Fit coefficients of "{kind}" features in top-scoring {feature_type} models'
)

df_shap = shap_dataframe_for_features(logreg, kept_features)
print(f'\nMean |SHAP| of each plotted "{kind}" feature (pooled over the models that use it):')
print(df_shap.assign(abs_shap=df_shap['shap_value'].abs()).groupby('feature_name', sort=False)['abs_shap'].mean().to_string())

fiddle_plot_long_form(
    df_shap,
    y='shap_value',
    xlabel='Feature $f$',
    ylabel='SHAP value $\\phi_f$ (log-odds)',
    title=f'SHAP values of "{kind}" features in top-scoring {feature_type} models'
)
