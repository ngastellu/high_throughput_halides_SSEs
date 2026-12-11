import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from feature_selection_summary_plot import (ALL_FEATURE_TYPES, FEATURE_TYPE_PARAMS,
                                            LOGREG_DIR, SIGMA_THRESHOLD, folds_label)
from shap_distributions import load_features, SIGMAS_CSV, STT_CSV
from shap_beeswarm_top_features import pooled_shap_values
from shap_cmap import red_blue

"""Exports the data behind the two panels of `final_paper_fig_shap_beeswarm.py` to CSV files, so the
figure can be re-made in Origin (or any other plotting software).

Panel (a) -> `<prefix>_loocv_scores.csv`: best LOOCV score vs. model size, one column per feature type
(wide format, empty cells where a feature type has no model of that size).

Panel (b) -> `<prefix>_beeswarm.csv`: one row per (feature, material) dot of the beeswarm. `shap_value`
and `y_position` are the exact (x, y) coordinates of the dot in the matplotlib figure (`y_position` is
the feature's row index plus the same jitter the plot uses, so the dots can be reproduced identically);
`color` is the hex colour matplotlib gives the dot, obtained by mapping `feature_value_normalized`
(the feature value min-max rescaled to [0, 1] within its row) through the blue->red SHAP colormap.
Note that the plot's y-axis is inverted: row 0 (`feature_rank` 0) is drawn at the TOP.
"""

# Same feature order (top to bottom) as the figure
ORDER_NAMES = ['nCa', 'nCl', 'nF', 'nLi', 'SDLC', 'nZr', 'PF', 'AFC', 'nBr', 'nIn']

# `plot_beeswarm` seeds its jitter generator with 0 and draws one batch of jitters per row, in order
JITTER_SEED = 0
JITTER_HALF_WIDTH = 0.25


def best_scores(feature_type):
    """Returns (nfeatures_list, best LOOCV score for each model size). Same as in
    `final_paper_fig_shap_beeswarm.py`, copied here so importing that script (and re-making the
    figure) is not needed."""
    params = FEATURE_TYPE_PARAMS[feature_type]
    nfeatures_list = params['nfeatures_list']
    top_scores = np.zeros(len(nfeatures_list))
    for k, n in enumerate(nfeatures_list):
        model_dir = (LOGREG_DIR / feature_type / f'sigma_threshold_{SIGMA_THRESHOLD}'
                     / f'{n}_features{params["stdized_lbl"]}' / folds_label)
        top_scores[k] = np.load(model_dir / 'all_scores.npy')[:, 1].max()
    return nfeatures_list, top_scores


def loocv_scores_dataframe(feature_types=ALL_FEATURE_TYPES):
    """Panel (a): best LOOCV score vs. # of features, one column per feature type."""
    columns = {}
    for feature_type in feature_types:
        nfeatures_list, top_scores = best_scores(feature_type)
        columns[feature_type] = pd.Series(top_scores, index=np.asarray(nfeatures_list))
    df = pd.DataFrame(columns)
    df.index.name = 'n_features'
    return df.sort_index().reset_index()


def material_ids():
    """`mat_id` of every sample, in the row order of the feature matrix returned by `load_features`."""
    df = pd.read_csv(STT_CSV).merge(pd.read_csv(SIGMAS_CSV), on='mat_id', how='right')
    return df['mat_id'].to_numpy()


def beeswarm_dataframe(order_names=ORDER_NAMES, background='train'):
    """Panel (b): one row per dot of the beeswarm."""
    logreg_mixed = LogRegModelsNFeatures('mixed')
    feature_names = get_feature_names('mixed')
    X, y = load_features('mixed')
    mat_ids = material_ids()
    assert len(mat_ids) == X.shape[0], 'mat_id list does not match the feature matrix'

    # SHAP values of every sample, for every feature, averaged over CV folds and over the distinct top
    # models that use that feature (NaN for features used by no top model).
    phi, frac_models = pooled_shap_values(logreg_mixed, X, background=background)

    names_dict = {fn: k for k, fn in enumerate(feature_names)}
    unknown = [fn for fn in order_names if fn not in names_dict]
    if unknown:
        raise ValueError(f'Unrecognized mixed feature(s): {unknown}. Available: {feature_names}')

    rng = np.random.default_rng(JITTER_SEED)
    rows = []
    for row, fn in enumerate(order_names):
        f = names_dict[fn]
        x = X[:, f]
        c = (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.full_like(x, 0.5)
        jitter = rng.uniform(-JITTER_HALF_WIDTH, JITTER_HALF_WIDTH, size=x.shape[0])
        rows.append(pd.DataFrame({
            'feature_name': fn,
            'feature_rank': row,
            'frac_models_using_feature': frac_models[f],
            'sample_index': np.arange(X.shape[0]),
            'mat_id': mat_ids,
            'superionic': y.astype(int),
            'shap_value': phi[:, f],
            'y_position': row + jitter,
            'feature_value': x,
            'feature_value_normalized': c,
            'color': [to_hex(red_blue(ci)) for ci in c],
        }))
    return pd.concat(rows, ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-o', '--out-prefix', type=Path, default=Path('final_paper_fig_shap_beeswarm'),
                        help='Prefix (path included) of the two output CSV files.')
    parser.add_argument('-b', '--background', choices=['train', 'full'], default='train',
                        help='Background data set used for the SHAP values (must match the figure).')
    args = parser.parse_args()

    scores_csv = args.out_prefix.with_name(args.out_prefix.name + '_loocv_scores.csv')
    beeswarm_csv = args.out_prefix.with_name(args.out_prefix.name + '_beeswarm.csv')

    df_scores = loocv_scores_dataframe()
    df_scores.to_csv(scores_csv, index=False)
    print(f'Saved panel (a) data to {scores_csv}  ({len(df_scores)} rows)')

    df_bee = beeswarm_dataframe(background=args.background)
    df_bee.to_csv(beeswarm_csv, index=False)
    print(f'Saved panel (b) data to {beeswarm_csv}  ({len(df_bee)} rows, '
          f'{df_bee["feature_name"].nunique()} features x {df_bee["sample_index"].nunique()} materials)')
