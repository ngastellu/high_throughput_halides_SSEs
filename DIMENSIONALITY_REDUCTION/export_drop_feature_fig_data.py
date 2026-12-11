import argparse
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from shap_distributions import load_features
from drop_feature_test import drop_feature_test

"""Exports the data behind the figure of `drop_feature_test.py` to a CSV that can be plotted as-is in
Origin (or any other plotting software).

The figure is a horizontal bar chart: one bar per feature, of length `mean_delta_logloss`, with
asymmetric error bars given by the bootstrap 95% CI. Origin wants error bars as *lengths* measured
from the bar's end (not as absolute CI bounds), so the exported file carries `err_minus`/`err_plus`
on top of the raw `ci_lo`/`ci_hi`.

Output columns:
    - rank: 1 for the feature with the largest increase in log-loss (= the top bar of the figure);
    - feature: the feature's name, to be used as the categorical tick label;
    - y_position: the Y value to plot the bar at, so that rank 1 lands at the TOP with Origin's
      default (upward) Y axis. matplotlib gets the same result by inverting the axis instead;
    - mean_delta_logloss: the bar length (X value);
    - err_minus, err_plus: error bar lengths, i.e. mean - ci_lo and ci_hi - mean;
    - ci_lo, ci_hi: the absolute bootstrap 95% CI bounds the error bars come from;
    - n_models, min_model, max_model, mean_materials_lost: not plotted, kept for reference (see the
      docstring of `drop_feature_test.py`).

The accompanying `*_notes.txt` records the figure's styling and the Origin recipe, so the plot can be
reproduced without reading this script.
"""

BAR_COLOR = '#EC1557'
XLABEL = 'Increase in LOO log-loss when dropped'

NOTES = """Drop-feature test figure -- data exported from `drop_feature_test.py`.

Data file: {csv}
Feature type: {feature_type} ({nmodels} top models with {nfeatures} features each)
Mean LOO log-loss of the full top models: {full_log_loss}

Figure: horizontal bar chart, one bar per feature.
    X = mean_delta_logloss          (bar length)
    Y = y_position                  (1 = bottom bar, {nbars} = top bar; rows are already sorted by
                                     decreasing bar length, so rank 1 is the top bar)
    X error bars = err_minus (minus direction), err_plus (plus direction)
                                    -- these are LENGTHS from the end of the bar, which is what
                                       Origin's "Asymmetric Error Bars" expects. The absolute CI
                                       bounds are in ci_lo/ci_hi if needed instead.
    Tick labels  = the `feature` column (in Origin: double-click the Y axis -> Tick Labels ->
                   Type = "Text from dataset" -> pick the `feature` column)
    A vertical line is drawn at X = 0 (black, 0.8 pt).

Styling of the original matplotlib figure:
    bar colour   {bar_color}
    error bars   black, cap size 3
    X axis label "{xlabel}"
    figure size  8 x 6 in, 300 dpi, LaTeX fonts

Origin, step by step:
    1. Import {csv} (File > Import > Single ASCII, comma delimiter).
    2. Set the column plot designations: y_position = X, mean_delta_logloss = Y,
       err_minus = yErr (minus), err_plus = yErr (plus).
       (Origin's bar-chart axes are swapped relative to the plot's orientation: the category column
       is the X designation even though the bars run horizontally.)
    3. Select those columns and use Plot > Bar, Pie, Area > Bar (horizontal bars).
    4. Set the Y tick labels to the `feature` column as described above.
    5. Add a vertical reference line at X = 0 (Axis dialog > Reference Lines).
"""


def origin_dataframe(df):
    """Adds the columns Origin needs (bar position, error bar lengths) to the drop test output."""
    out = df.reset_index().rename(columns={'index': 'rank'})
    out['y_position'] = len(out) - out['rank'] + 1  # rank 1 at the top, Y axis pointing up
    out['err_minus'] = out['mean_delta_logloss'] - out['ci_lo']
    out['err_plus'] = out['ci_hi'] - out['mean_delta_logloss']
    return out[['rank', 'feature', 'y_position', 'mean_delta_logloss', 'err_minus', 'err_plus',
                'ci_lo', 'ci_hi', 'n_models', 'min_model', 'max_model', 'mean_materials_lost']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feature_type', choices=['structural', 'compositional', 'mixed'])
    parser.add_argument('-n', '--n-features', type=int, default=10, help='Test the n features used most often by the top models.')
    parser.add_argument('-f', '--features', nargs='+', default=None, help='Names of the features to test. Overrides --n-features.')
    parser.add_argument('--n-boot', type=int, default=5000, help='Number of bootstrap resamples for the CIs.')
    parser.add_argument('-j', '--n-jobs', type=int, default=-1, help='Number of parallel jobs for the LOO refits.')
    parser.add_argument('-o', '--out-csv', type=Path, default=Path('drop_feature_test_origin.csv'))
    parser.add_argument('--from-csv', type=Path, default=None,
                        help='Re-format an existing `drop_feature_test.py --save-csv` output instead of '
                             'redoing the (expensive) LOO refits.')
    args = parser.parse_args()

    if args.from_csv is not None:
        # Re-formatting only: the top models (which live outside the repo) are not needed.
        df = pd.read_csv(args.from_csv, index_col='rank')
        logreg, full_log_loss = None, None
    else:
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

        print(f'{logreg.nmodels} top {args.feature_type} models with {logreg.nfeatures} features; '
              f'testing {len(features)} features')
        df, full_log_loss = drop_feature_test(logreg, X, y, features, n_boot=args.n_boot, n_jobs=args.n_jobs)
        print(df.to_string(float_format=lambda v: f'{v:.3f}'))
        print(f'\nMean LOO log-loss of the full top models: {full_log_loss:.3f}')

    df_origin = origin_dataframe(df)
    df_origin.to_csv(args.out_csv, index=False, float_format='%.10g')
    print(f'\nSaved the figure data to {args.out_csv}  ({len(df_origin)} bars)')

    notes_txt = args.out_csv.with_name(args.out_csv.stem + '_notes.txt')
    unknown_ll = 'unknown (re-exported from an existing CSV)'
    notes_txt.write_text(NOTES.format(
        csv=args.out_csv.name, feature_type=args.feature_type, nbars=len(df_origin),
        bar_color=BAR_COLOR, xlabel=XLABEL,
        nmodels='?' if logreg is None else logreg.nmodels,
        nfeatures='?' if logreg is None else logreg.nfeatures,
        full_log_loss=unknown_ll if full_log_loss is None else f'{full_log_loss:.3f}'))
    print(f'Saved the plotting notes to {notes_txt}')
