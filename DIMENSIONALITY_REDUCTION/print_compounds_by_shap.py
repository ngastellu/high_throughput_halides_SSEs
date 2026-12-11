import argparse
import json
import numpy as np
import pandas as pd
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names, PARENT_DIR
from shap_distributions import load_features, SIGMAS_CSV
from shap_beeswarm_top_features import pooled_shap_values

"""Prints the composition of every compound of known ionic conductivity, ranked by the (pooled, fold-averaged) SHAP value of a
given feature across the top-scoring models of a given feature type (see `pooled_shap_values` in `shap_beeswarm_top_features.py`).

Compositions are read from `compositions.json` (one entry per `mat_id`, as written by `write_compositions_json.py`); the row order
of the feature matrix `X` returned by `load_features` matches the `mat_id` order of the sigma CSV merged in `parse_data`, so the two
are joined on `mat_id`.
"""

COMPOSITIONS_JSON = PARENT_DIR.parent / 'compositions.json'


def load_mat_ids():
    """mat_id of every sample in `load_features`'s `X`, in the same row order."""
    return pd.read_csv(SIGMAS_CSV)['mat_id'].to_numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-t', '--feature-type', choices=['structural', 'compositional', 'mixed'], default='mixed')
    parser.add_argument('-f', '--feature', default='nCa', help='Feature whose SHAP values are used to rank the compounds.')
    parser.add_argument('-b', '--background', choices=['train', 'full'], default='train')
    parser.add_argument('--ascending', action='store_true', help='Rank from lowest to highest SHAP value (default: highest first).')
    args = parser.parse_args()

    logreg = LogRegModelsNFeatures(args.feature_type)
    feature_names = get_feature_names(args.feature_type)
    if args.feature not in feature_names:
        raise ValueError(f'Unrecognized {args.feature_type} feature: {args.feature}. Available: {feature_names}')
    ifeature = feature_names.index(args.feature)

    X, y = load_features(args.feature_type)
    mat_ids = load_mat_ids()

    phi, frac_models = pooled_shap_values(logreg, X, background=args.background)
    if frac_models[ifeature] == 0:
        raise ValueError(f'Feature {args.feature!r} is not used by any top {args.feature_type} model, so it has no SHAP values.')

    compositions = json.load(COMPOSITIONS_JSON.open())

    df = pd.DataFrame({
        'mat_id': mat_ids,
        'composition': [compositions[str(m)]['composition'] for m in mat_ids],
        f'shap_{args.feature}': phi[:, ifeature],
    }).sort_values(f'shap_{args.feature}', ascending=args.ascending).reset_index(drop=True)

    pd.set_option('display.width', 200)
    pd.set_option('display.max_rows', None)
    print(f'Compounds ranked by SHAP value of {args.feature!r} ({args.feature_type} models, {args.background} background):')
    print(df.to_string(index=False))
