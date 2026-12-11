import argparse
from pathlib import Path
from collections import Counter
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from shap_distributions import load_features
from qcnico.plt_utils import setup_tex

"""Drop-feature test on the top-scoring logistic regression models of a given feature type.

For each selected feature f, every top model using f is refit without f, and the increase in held-out (LOO) log-loss is measured.
Features are ranked by the per-sample increase in log-loss, averaged over the models that use them. This measures each feature's
*unique* contribution given the rest of its model: a feature whose information is also carried by another feature of the same model
scores low.

The refits use a clone of the saved models' pipeline (scaler + logistic regression, with the same hyperparameters), so the test
matches whatever penalty the top models were trained with.

Output columns:
    - n_models: number of top models using the feature;
    - mean_delta_logloss: increase in LOO log-loss when the feature is dropped, averaged over samples and over those models;
    - ci_lo, ci_hi: bootstrap (over samples) 95% CI of mean_delta_logloss;
    - min_model, max_model: smallest/largest increase among individual models;
    - mean_materials_lost: average number of materials that are correctly classified (LOO) with the feature, minus without it.
"""

LOG_LOSS_EPS = 1e-15


def per_sample_log_loss(p, y, eps=LOG_LOSS_EPS):
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


class LOOPredictor:
    """Computes (and caches) the LOO predicted probabilities of a pipeline for a given feature subset."""
    def __init__(self, pipeline, X, y, n_jobs=-1):
        self.pipeline, self.X, self.y, self.n_jobs = pipeline, X, y, n_jobs
        self.cache = {}

    def __call__(self, features):
        key = tuple(sorted(int(f) for f in features))
        if key not in self.cache:
            self.cache[key] = cross_val_predict(clone(self.pipeline), self.X[:, list(key)], self.y, cv=LeaveOneOut(),
                                                method='predict_proba', n_jobs=self.n_jobs)[:, 1]
        return self.cache[key]


def drop_feature_test(logreg, X, y, features, n_boot=5000, n_jobs=-1, seed=0):
    """Runs the drop test for each feature index in `features`; returns a DataFrame sorted by decreasing mean_delta_logloss."""
    pipeline = joblib.load(logreg.datadir / f'model-{logreg.model_inds[0]}' / 'models.joblib')[0]
    loo_p = LOOPredictor(pipeline, X, y, n_jobs=n_jobs)
    feature_names = get_feature_names(logreg.feature_type)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(y), (n_boot, len(y)))

    rows = []
    for f in features:
        deltas, materials_lost = [], []
        for fs in logreg.feature_sets:
            fs = list(fs)
            if f not in fs:
                continue
            p_full, p_drop = loo_p(fs), loo_p([g for g in fs if g != f])
            deltas.append(per_sample_log_loss(p_drop, y) - per_sample_log_loss(p_full, y))
            materials_lost.append(((p_full >= 0.5) == y).sum() - ((p_drop >= 0.5) == y).sum())
        if not deltas:
            raise ValueError(f'Feature {feature_names[f]} is not used by any top {logreg.feature_type} model.')

        D = np.mean(deltas, axis=0)  # per-sample increase, averaged over the models using f
        boot = D[boot_idx].mean(axis=1)
        per_model = [d.mean() for d in deltas]
        rows.append({
            'feature': feature_names[f],
            'n_models': len(deltas),
            'mean_delta_logloss': D.mean(),
            'ci_lo': np.percentile(boot, 2.5),
            'ci_hi': np.percentile(boot, 97.5),
            'min_model': min(per_model),
            'max_model': max(per_model),
            'mean_materials_lost': np.mean(materials_lost),
        })

    df = pd.DataFrame(rows).sort_values('mean_delta_logloss', ascending=False).reset_index(drop=True)
    df.index += 1
    full_log_loss = np.mean([per_sample_log_loss(loo_p(fs), y).mean() for fs in logreg.feature_sets])
    return df, full_log_loss


def plot_drop_test(df, full_log_loss, title=None, ax=None, show=True):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8,6), dpi=300)
    ypos = np.arange(df.shape[0])
    ax.barh(ypos, df['mean_delta_logloss'], color='#EC1557',
            xerr=[df['mean_delta_logloss'] - df['ci_lo'], df['ci_hi'] - df['mean_delta_logloss']], capsize=3)
    ax.axvline(0, c='k', lw=0.8)
    ax.set_yticks(ypos, labels=[f'{fn}' for fn in df['feature']])
    # ax.set_yticks(ypos, labels=[f'{fn} ({n})' for fn, n in zip(df['feature'], df['n_models'])])
    ax.invert_yaxis()
    ax.set_xlabel(f'Increase in LOO log-loss when dropped')# (full models: {full_log_loss:.3f})')
    if title is not None:
        ax.set_title(title)
    plt.savefig('drop_feature_test.png')
    if show:
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feature_type', choices=['structural', 'compositional', 'mixed'])
    parser.add_argument('-n', '--n-features', type=int, default=10, help='Test the n features used most often by the top models.')
    parser.add_argument('-f', '--features', nargs='+', default=None, help='Names of the features to test. Overrides --n-features.')
    parser.add_argument('--n-boot', type=int, default=5000, help='Number of bootstrap resamples for the CIs.')
    parser.add_argument('-j', '--n-jobs', type=int, default=-1, help='Number of parallel jobs for the LOO refits.')
    parser.add_argument('-o', '--save-csv', type=Path, default=None)
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()

    logreg = LogRegModelsNFeatures(args.feature_type)
    feature_names = get_feature_names(args.feature_type)
    X, y = load_features(args.feature_type)

    if args.features is not None:
        unknown = [fn for fn in args.features if fn not in feature_names]
        if unknown:
            raise ValueError(f'Unrecognized {args.feature_type} feature(s): {unknown}. Available: {feature_names}')
        features = [feature_names.index(fn) for fn in args.features]
    else:
        counts = Counter(int(f) for fs in logreg.feature_sets for f in fs)
        features = [f for f, _ in counts.most_common(args.n_features)]

    print(f'{logreg.nmodels} top {args.feature_type} models with {logreg.nfeatures} features; testing {len(features)} features')
    df, full_log_loss = drop_feature_test(logreg, X, y, features, n_boot=args.n_boot, n_jobs=args.n_jobs)
    print(df.to_string(float_format=lambda v: f'{v:.3f}'))
    print(f'\nMean LOO log-loss of the full top models: {full_log_loss:.3f}')

    if args.save_csv is not None:
        df.to_csv(args.save_csv, index_label='rank')
        print(f'Saved to {args.save_csv}')

    if not args.no_plot:
        setup_tex()
        plot_drop_test(df, full_log_loss)
        # plot_drop_test(df, full_log_loss, title=f'Drop-feature test: top {args.feature_type} models ({logreg.nfeatures} features)')
