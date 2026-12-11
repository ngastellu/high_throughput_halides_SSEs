import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names, PARENT_DIR
from utils_feature_selection import parse_data
from qcnico.plt_utils import setup_tex
from matplotlib.colors import LinearSegmentedColormap

red_blue = LinearSegmentedColormap.from_list(
    "red_blue", ["#008bfb", "#ff0051"]  # blue (low) -> red (high)
)

"""Computes the SHAP value distributions of the CV-set of logistic regression models trained on a given top-scoring feature combo
(i.e. one `model-<index>` directory in `top_models_<n>_features`).

For a linear model on (assumed independent) features, SHAP values are exact and have a closed form. In log-odds space, the SHAP value
of feature f for sample i under fold model k is:
    phi_{kif} = theta_{kf} * (z_{kif} - E_bg[z_{kf}])
where z_k = scaler_k.transform(x) are the standardized features seen by fold model k, and E_bg is an average over a background data set.
This is what `shap.LinearExplainer` (interventional) computes, so no `shap` dependency is needed.

Background options:
    - 'train': each fold's own training set. Since each fold's StandardScaler was fit on its training set, E_bg[z_k] = 0 exactly.
    - 'full': the full data set (training + held-out samples).
"""

SIGMAS_CSV = PARENT_DIR.parent / 'ML_IONIC_CONDUCTIVITY_step8' / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv'
STT_CSV = PARENT_DIR / 'Nico_stts_featurized_all_anions_no_sigmas.csv'
COMP_CSV = PARENT_DIR / 'compositions_fractions_all_mats.csv'
SIGMA_THRESHOLD = 1


def load_features(feature_type, sigma_threshold=SIGMA_THRESHOLD):
    if feature_type == 'structural':
        X, y = parse_data(STT_CSV, SIGMAS_CSV, sigma_threshold)
    elif feature_type == 'compositional':
        X, y = parse_data(COMP_CSV, SIGMAS_CSV, sigma_threshold)
    elif feature_type == 'mixed':
        X_stt, y = parse_data(STT_CSV, SIGMAS_CSV, sigma_threshold)
        X_comp, y = parse_data(COMP_CSV, SIGMAS_CSV, sigma_threshold)
        X = np.concatenate((X_stt, X_comp), axis=1)
    else:
        raise ValueError('Unrecognized feature type: ', feature_type)
    return X, y


def linear_shap_values(models, X_s, background='train'):
    """Returns an array of shape (n_folds, n_samples, n_features) containing the SHAP values (in log-odds space)
    of every sample in `X_s` under each fold model in `models`."""
    phis = np.zeros((len(models), *X_s.shape))
    for k, m in enumerate(models):
        z = m['scaler'].transform(X_s)
        if background == 'train':
            z_bg = np.zeros(X_s.shape[1])
        elif background == 'full':
            z_bg = z.mean(axis=0)
        else:
            raise ValueError('Unrecognized background: ', background)
        phis[k] = m['model'].coef_[0] * (z - z_bg)
    return phis


def shap_dataframe(phis, X_s, y, feature_names):
    """Long-form DataFrame with one row per (fold, sample, feature)."""
    nfolds, nsamples, nfeatures = phis.shape
    return pd.DataFrame({
        'fold_index': np.repeat(np.arange(nfolds), nsamples * nfeatures),
        'sample_index': np.tile(np.repeat(np.arange(nsamples), nfeatures), nfolds),
        'feature_name': np.tile(feature_names, nfolds * nsamples),
        'feature_value': np.tile(X_s.ravel(), nfolds),
        'label': np.tile(np.repeat(y, nfeatures), nfolds),
        'shap_value': phis.ravel(),
    })


def plot_beeswarm(phis_avg, X_s, feature_names, order, ax=None, cmap='coolwarm', dotsize=10, show=True):
    """SHAP summary plot: one row per feature, each dot is a sample (fold-averaged SHAP value), coloured by its feature value."""
    if ax is None:
        fig, ax = plt.subplots()
    cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    rng = np.random.default_rng(0)
    m = np.inf
    M = -np.inf
    for row, f in enumerate(order):
        if np.min(phis_avg[:,f]) < m:
            m = np.min(phis_avg[:,f])
        if np.max(phis_avg[:,f]) > M:
            M = np.max(phis_avg[:,f])
        x = X_s[:, f]
        c = (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.full_like(x, 0.5)
        jitter = rng.uniform(-0.25, 0.25, size=x.shape[0])
        ax.scatter(phis_avg[:, f], row + jitter, c=cmap(c), s=dotsize, alpha=0.8, lw=0)
        print(f'|ϕ_{feature_names[f]}| = {np.mean(np.abs(phis_avg[:,f]))}')
    ax.axvline(x=0, c='k', ls='--', lw=0.8, alpha=0.6)
    ax.set_yticks(range(len(order)), labels=[feature_names[f] for f in order])
    ax.set_xticks([-8, -6, -4, -2, 0, 2])
    print(f'{m = }')
    print(f'{M = }')
    ax.invert_yaxis()
    ax.set_xlabel('Shapley value $\\langle\phi_{ji}\\rangle$')
    cbar = plt.colorbar(plt.cm.ScalarMappable(cmap=cmap), ax=ax, ticks=[0.05, 0.95])
    cbar.ax.set_yticklabels(['low', 'high'])
    cbar.set_label('Feature value')
    if show:
        plt.show()


def plot_mean_abs_shap(phis, feature_names, order, ax=None, show=True):
    """Mean |SHAP| per feature; error bars show the spread (std) of that quantity across CV folds."""
    if ax is None:
        fig, ax = plt.subplots()
    mean_abs_per_fold = np.abs(phis).mean(axis=1)  # shape (n_folds, n_features)
    ax.barh(range(len(order)), mean_abs_per_fold.mean(axis=0)[order],
            xerr=mean_abs_per_fold.std(axis=0)[order], color='#EC1557')
    ax.set_yticks(range(len(order)), labels=[feature_names[f] for f in order])
    ax.invert_yaxis()
    ax.set_xlabel('$\\langle|\\phi_f|\\rangle$ (log-odds)')
    if show:
        plt.show()


def plot_shap_violins(df, order_names, ax=None, show=True):
    """Distribution of all SHAP values (all folds x all samples) for each feature."""
    if ax is None:
        fig, ax = plt.subplots()
    sns.violinplot(data=df, x='feature_name', y='shap_value', order=order_names, color='#EC1557', inner=None, cut=0, ax=ax)
    ax.axhline(y=0, c='k', ls='--', lw=0.8, alpha=0.6)
    ax.set_xlabel('Feature $f$')
    ax.set_ylabel('SHAP value $\\phi_f$ (log-odds)')
    if show:
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feature_type', choices=['structural', 'compositional', 'mixed'])
    parser.add_argument('-m', '--model-index', type=int, default=None,
                        help='Index of the top model (i.e. `model-<index>` directory). Defaults to the first one in summary_info.json.')
    parser.add_argument('-b', '--background', choices=['train', 'full'], default='train')
    parser.add_argument('-o', '--save-csv', type=Path, default=None, help='Save the long-form SHAP DataFrame to this path.')
    args = parser.parse_args()

    logreg = LogRegModelsNFeatures(args.feature_type)
    model_index = logreg.model_inds[0] if args.model_index is None else args.model_index
    if model_index not in logreg.model_inds:
        raise ValueError(f'Model {model_index} is not a top {args.feature_type} model. Available: {logreg.model_inds}')
    features = logreg.feature_sets[logreg.model_inds == model_index][0]

    all_feature_names = get_feature_names(args.feature_type)
    feature_names = [all_feature_names[i] for i in features]
    print(f'Model {model_index} ({args.feature_type}): {feature_names}')

    X, y = load_features(args.feature_type)
    X_s = X[:, features]
    models = joblib.load(logreg.datadir / f'model-{model_index}' / 'models.joblib')

    phis = linear_shap_values(models, X_s, background=args.background)
    df = shap_dataframe(phis, X_s, y, feature_names)
    if args.save_csv is not None:
        df.to_csv(args.save_csv, index=False)
        print(f'Saved SHAP values to {args.save_csv}')

    # Averaging SHAP values over folds gives the exact SHAP values of the fold-averaged logit
    phis_avg = phis.mean(axis=0)
    order = np.argsort(np.abs(phis_avg).mean(axis=0))[::-1]
    order_names = [feature_names[f] for f in order]

    summary = pd.DataFrame({
        'mean_abs_shap': np.abs(phis_avg).mean(axis=0),
        'mean_abs_shap_fold_std': np.abs(phis).mean(axis=1).std(axis=0),
        'min_shap': phis_avg.min(axis=0),
        'max_shap': phis_avg.max(axis=0),
    }, index=feature_names).iloc[order]
    print(summary)

    setup_tex()
    fig, axs = plt.subplots(1, 2, sharey=True, gridspec_kw={'width_ratios': [3, 1]})
    plot_beeswarm(phis_avg, X_s, feature_names, order, ax=axs[0], show=False)
    plot_mean_abs_shap(phis, feature_names, order, ax=axs[1], show=False)
    fig.suptitle(f'{args.feature_type} model {model_index}')
    plt.show()

    plot_shap_violins(df, order_names, show=False)
    plt.title(f'{args.feature_type} model {model_index} (all CV folds)')
    plt.show()
