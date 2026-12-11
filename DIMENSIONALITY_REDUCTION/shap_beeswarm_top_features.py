import argparse
import joblib
import numpy as np
import matplotlib.pyplot as plt
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from shap_distributions import load_features, linear_shap_values, plot_beeswarm
from qcnico.plt_utils import setup_tex

"""SHAP beeswarm of the top-n features across all top-scoring models of a given feature type.

For every feature f, the (fold-averaged) SHAP value of each material is averaged over the distinct top models (i.e. distinct feature
combinations) that use f, so each material contributes exactly one dot per feature. Dots are coloured by the feature value of that
material. Features are ranked by mean |SHAP| (log-odds units), and the fraction of distinct models using each feature is shown in the
y-tick labels. Features used by a smaller fraction of distinct models than `--min-frac-models` are excluded before ranking.

Alternatively, `--features` plots the named features, in the order given, and overrides both `--n-features` and `--min-frac-models`.
"""


def pooled_shap_values(logreg, X, background='train'):
    """Returns (phi, frac_models): `phi` has shape (n_samples, n_all_features) and holds, for each feature, the SHAP value of each sample
    averaged over the distinct top models using it (NaN columns for features no model uses); `frac_models` has shape (n_all_features,)."""
    distinct_sets = {tuple(sorted(fs)) for fs in logreg.feature_sets}
    n_features_total = X.shape[1]
    phi_sum = np.zeros((X.shape[0], n_features_total))
    counts = np.zeros(n_features_total)
    seen = set()
    for imodel, features in zip(logreg.model_inds, logreg.feature_sets):
        key = tuple(sorted(features))
        if key in seen:
            continue
        seen.add(key)
        models = joblib.load(logreg.datadir / f'model-{imodel}' / 'models.joblib')
        phi = linear_shap_values(models, X[:, features], background=background).mean(axis=0)  # (n_samples, n_features_in_model)
        phi_sum[:, features] += phi
        counts[features] += 1
    with np.errstate(invalid='ignore', divide='ignore'):
        phi_avg = phi_sum / counts[None, :]
    return phi_avg, counts / len(distinct_sets)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feature_type', choices=['structural', 'compositional', 'mixed'])
    parser.add_argument('-n', '--n-features', type=int, default=10, help='Number of top features (by mean |SHAP|) to plot.')
    parser.add_argument('-f', '--features', nargs='+', default=None,
                        help='Names of the features to plot, in the order given. Overrides --n-features and --min-frac-models.')
    parser.add_argument('--min-frac-models', type=float, default=0.3,
                        help='Features used by a smaller fraction of distinct models are excluded.')
    parser.add_argument('-b', '--background', choices=['train', 'full'], default='train')
    args = parser.parse_args()

    logreg = LogRegModelsNFeatures(args.feature_type)
    feature_names = get_feature_names(args.feature_type)
    X, y = load_features(args.feature_type)

    phi, frac_models = pooled_shap_values(logreg, X, background=args.background)

    if args.features is not None:
        unknown = [fn for fn in args.features if fn not in feature_names]
        if unknown:
            raise ValueError(f'Unrecognized {args.feature_type} feature(s): {unknown}. Available: {feature_names}')
        selected = np.array([feature_names.index(fn) for fn in args.features])  # global feature indices, in the order given
        unused = [feature_names[f] for f in selected if frac_models[f] == 0]
        if unused:
            raise ValueError(f'Feature(s) not used by any top {args.feature_type} model, so they have no SHAP values: {unused}')
        header = f'Selected {args.feature_type} features'
    else:
        candidates = np.flatnonzero(frac_models >= args.min_frac_models)
        if candidates.size == 0:
            raise ValueError(f'No feature is used by at least a fraction {args.min_frac_models} of distinct models.')

        mean_abs = np.abs(phi[:, candidates]).mean(axis=0)
        selected = candidates[np.argsort(mean_abs)[::-1][:args.n_features]]  # global feature indices, by decreasing mean |SHAP|
        header = f'Top {len(selected)} {args.feature_type} features by mean |SHAP|'

    labels = [f'{feature_names[f]} ({100 * frac_models[f]:.0f}\%)' for f in selected]  # escaped for LaTeX
    print(f'{header} (fraction of distinct models using each in parentheses):')
    for f, lab in zip(selected, labels):
        print(f'  {lab.replace(chr(92), "")}: {np.abs(phi[:, f]).mean():.3f}')

    setup_tex()
    fig, ax = plt.subplots()
    plot_beeswarm(phi[:, selected], X[:, selected], labels, np.arange(len(selected)), ax=ax, show=False)
    ax.set_title(f'{args.feature_type} features')
    plt.show()
