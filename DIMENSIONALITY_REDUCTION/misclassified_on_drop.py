import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from shap_distributions import load_features, STT_CSV, SIGMAS_CSV
from drop_feature_test import LOOPredictor

"""For each top-scoring model of a given feature type that uses a given feature (default: SDLC), lists the materials whose LOO
classification changes when that feature is dropped and the model is refit (with the same pipeline settings as the saved models).

By default, only the materials that become misclassified (correct with the feature, wrong without it) are listed; `--all-changes`
also lists the materials that become correctly classified without the feature.
"""

COMPOSITIONS_JSON = Path('~/Desktop/simulation_outputs/halides/compositions.json').expanduser()


def material_info(y):
    """DataFrame with the mat_id, composition and conductivity of each sample, in the same order as the rows of `load_features`."""
    df = pd.read_csv(STT_CSV).merge(pd.read_csv(SIGMAS_CSV), on='mat_id', how='right')[['mat_id', 'sigma_Li[mS/cm]']]
    if len(df) != len(y):
        raise ValueError(f'Sample ordering mismatch: {len(df)} materials vs {len(y)} labels.')
    compositions = json.load(open(COMPOSITIONS_JSON))
    df['composition'] = [compositions[str(m)]['composition'] for m in df['mat_id']]
    df['class'] = y.astype(int)
    return df


def classification_changes(logreg, X, y, feature, n_jobs=-1):
    """One row per (model, material) whose LOO classification changes when `feature` (index) is dropped from that model."""
    pipeline = joblib.load(logreg.datadir / f'model-{logreg.model_inds[0]}' / 'models.joblib')[0]
    loo_p = LOOPredictor(pipeline, X, y, n_jobs=n_jobs)
    feature_names = get_feature_names(logreg.feature_type)
    info = material_info(y)

    rows = []
    for imodel, fs in zip(logreg.model_inds, logreg.feature_sets):
        fs = list(fs)
        if feature not in fs:
            continue
        p_full, p_drop = loo_p(fs), loo_p([f for f in fs if f != feature])
        correct_full, correct_drop = (p_full >= 0.5) == y, (p_drop >= 0.5) == y
        for i in np.flatnonzero(correct_full != correct_drop):
            rows.append({
                'model_index': imodel,
                'model_features': ', '.join(feature_names[f] for f in fs),
                'sample_index': i,
                **info.loc[i].to_dict(),
                'p_full': p_full[i],
                'p_dropped': p_drop[i],
                'change': 'misclassified' if correct_full[i] else 'fixed',
            })
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feature_type', nargs='?', default='mixed', choices=['structural', 'compositional', 'mixed'])
    parser.add_argument('-f', '--feature', default='SDLC', help='Feature to drop (default: SDLC).')
    parser.add_argument('--all-changes', action='store_true', help='Also list materials that become correctly classified.')
    parser.add_argument('-j', '--n-jobs', type=int, default=-1)
    parser.add_argument('-o', '--save-csv', type=Path, default=None)
    args = parser.parse_args()

    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)

    logreg = LogRegModelsNFeatures(args.feature_type)
    feature_names = get_feature_names(args.feature_type)
    if args.feature not in feature_names:
        raise ValueError(f'Unrecognized {args.feature_type} feature: {args.feature}. Available: {feature_names}')
    X, y = load_features(args.feature_type)

    df = classification_changes(logreg, X, y, feature_names.index(args.feature), n_jobs=args.n_jobs)
    if df.empty:
        raise SystemExit(f'No top {args.feature_type} model uses {args.feature}.')
    if not args.all_changes:
        df = df[df['change'] == 'misclassified']

    cols = ['sample_index', 'mat_id', 'composition', 'sigma_Li[mS/cm]', 'class', 'p_full', 'p_dropped', 'change']
    print(f'Top {args.feature_type} models ({logreg.nfeatures} features) using {args.feature}: '
          f'{sum(feature_names.index(args.feature) in fs for fs in logreg.feature_sets)}/{logreg.nmodels}')
    for (imodel, model_features), df_m in df.groupby(['model_index', 'model_features'], sort=False):
        print(f'\n=== Model {imodel}: {model_features} ===')
        print(df_m[cols].to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    summary = df.groupby(['mat_id', 'composition', 'sigma_Li[mS/cm]', 'class', 'change']).size().rename('n_models')
    print(f'\n=== Summary: materials affected by dropping {args.feature} (number of models) ===')
    print(summary.reset_index().sort_values('n_models', ascending=False).to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    if args.save_csv is not None:
        df.to_csv(args.save_csv, index=False)
        print(f'\nSaved to {args.save_csv}')
