import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import Normalize, to_hex
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from shap_distributions import load_features
from shap_feature_roles import feature_roles

"""Exports the data behind the feature correlation heatmap of `shap_feature_roles.py` (`corr_heatmap.png`)
to CSV files, so the figure can be re-made in Origin (or any other plotting software).

The figure is a square heatmap of corr(x_j, x_j') over the features used by the top models, with the rows
and columns reordered so that the correlation clusters ("roles") found by `feature_roles` are contiguous,
and each multi-feature role outlined in pink.

Two files are written:
    - `<prefix>.csv`: one row per *cell* of the heatmap (long/tidy format), carrying the correlation and
      the exact colour the current figure gives that cell. This is the file that documents the figure;
    - `<prefix>_matrix.csv`: the same correlations as a square matrix, in the plotted order, which is the
      shape Origin's heatmap tools actually want as input.

Only the feature sets of the top models are needed (to know which features the heatmap covers and how the
roles cluster), so unlike `shap_feature_roles.py` this script does not load the fitted models.
"""

CMAP_NAME = 'RdBu_r'
VMIN, VMAX = -1.0, 1.0
OUTLINE_COLOR = '#EC1557'
GAP_COLOR = 'white'

NOTES = """Feature correlation heatmap (`corr_heatmap.png`) -- data exported from `shap_feature_roles.py`.

Data files: {csv}         (one row per heatmap cell; the colours live here)
            {matrix_csv}  (the same correlations as a square matrix, for Origin's heatmap tools)

Feature type: {feature_type} ({nmodels} top models with {nfeatures} features each)
Heatmap size: {n} x {n} features (every feature used by at least one top model)
Roles: correlation clusters, average linkage on 1 - |corr|, cut at |corr| >= {corr_threshold}

--------------------------------------------------------------------------------------------------
COLUMNS OF {csv}
--------------------------------------------------------------------------------------------------
row, col        1-based position of the cell in the figure. row 1 is the TOP row and col 1 is the
                LEFTMOST column, i.e. they read like the picture, not like a plot with an upward Y
                axis. The matrix is symmetric, so the full square is exported (both triangles).
feature_row     name of the feature on the Y axis for this cell (row `row`).
feature_col     name of the feature on the X axis for this cell (column `col`).
corr            the Pearson correlation corr(x_j, x_j') between the two features, over the {nsamples}
                materials. This is the number the colour encodes. Diagonal cells are exactly 1.
abs_corr        |corr|. Not plotted: the clustering that sets the row/column order is based on it,
                while the COLOUR is based on the signed `corr`.
color_hex       the colour of the cell in the current figure, as a hex code: `corr` mapped through
                matplotlib's "{cmap}" colormap with the scale fixed to [{vmin:g}, {vmax:g}]. Fixing the
                scale is what makes 0 the pale midpoint; if you let Origin autoscale its own colormap
                to the data range instead, the colours will NOT match.
role_row        the role (correlation cluster) that `feature_row` belongs to. Same number = same role.
role_col        same, for `feature_col`.
in_role_block   TRUE for the cells inside one of the pink outlined squares, i.e. role_row == role_col
                AND that role has more than one member. Single-feature roles are not outlined.

--------------------------------------------------------------------------------------------------
PLOTTED ORDER (row 1 -> row {n}, and identically col 1 -> col {n})
--------------------------------------------------------------------------------------------------
{order_table}
--------------------------------------------------------------------------------------------------
PINK OUTLINED BLOCKS (1-based, inclusive positions along both axes)
--------------------------------------------------------------------------------------------------
{block_table}
--------------------------------------------------------------------------------------------------
STYLING OF THE CURRENT FIGURE
--------------------------------------------------------------------------------------------------
colormap           {cmap}, fixed to [{vmin:g}, {vmax:g}] (see `color_hex` above)
colorbar label     corr(x_j, x_j')   [LaTeX: $\\mathrm{{corr}}(x_j, x_{{j'}})$], font size 30
tick labels        the feature names, font size 25, X labels rotated 90 degrees, no tick marks
role outlines      {outline_color}, line width 3.0, drawn around each block listed above
role separators    {gap_color} lines, width 2.5, drawn on the boundaries between those blocks
axes               no frame/spines
figure size        {figsize}, 300 dpi, LaTeX fonts

--------------------------------------------------------------------------------------------------
HOW TO REBUILD IT IN ORIGIN
--------------------------------------------------------------------------------------------------
The short way, using {matrix_csv}:

 1. File > Import > Single ASCII, pick {matrix_csv}, comma delimiter. The first column holds the
    feature names and the first row is the header; set "Number of Subheader Lines" so the feature
    names are read as the column LABELS rather than as data.
 2. Select only the {n} x {n} numeric cells, then Worksheet > Convert to Matrix > Direct. In the
    dialog set "Data Format" to "Data Without X and Y" -- the rows and columns are already in the
    plotted order, so no sorting or gridding is needed.
 3. With the matrix selected: Plot > Contour > Heat Map.
 4. Double-click the plot > Colormap tab. Set the level range from {vmin:g} to {vmax:g} (NOT
    autoscaled) and load a red-blue diverging palette reversed so that -1 is blue and +1 is dark red.
    Turn "Labels" off. If the exact colours matter, build the palette from the `color_hex` column of
    {csv} instead -- those are the values the current figure uses.
 5. Axis tick labels: use the feature names from the PLOTTED ORDER table above (X axis rotated 90
    degrees). Make sure the Y axis runs TOP to BOTTOM, so row 1 ({first_feature}) is at the top.
 6. Draw the role outlines by hand: add a rectangle (Tools > Rectangle) over each block in the PINK
    OUTLINED BLOCKS table, no fill, border {outline_color}, width 3. Add white separator lines on the
    block boundaries if you want the gaps of the original.

If you would rather drive Origin from the cell list in {csv}: set `col` as X, `row` as Y and `corr`
as Z, then Worksheet > Convert to Matrix > XYZ Gridding (the grid is already regular). Everything
else is the same. Remember to reverse the Y axis so row 1 ends up at the top.
"""


def heatmap_order(df_roles, order):
    """The row/column order of the figure: the dendrogram leaf order `order`, re-sorted so that each role
    occupies a contiguous block (roles ranked by where they first appear among the leaves). Copied from
    `plot_role_heatmap`, so that exporting the data does not require re-making the figure."""
    roles = df_roles.sort_values('feature_index')['role'].to_numpy()
    leaf_pos = np.empty(len(order), dtype='int')
    leaf_pos[order] = np.arange(len(order))
    first_pos = {r: leaf_pos[roles == r].min() for r in np.unique(roles)}
    return sorted(range(len(order)), key=lambda i: (first_pos[roles[i]], leaf_pos[i]))


def role_blocks(ordered_roles):
    """(lo, hi) 0-based half-open position ranges of the outlined blocks, i.e. the roles with >1 member."""
    boundaries = np.flatnonzero(ordered_roles[1:] != ordered_roles[:-1]) + 1
    return [(lo, hi) for lo, hi in zip(np.r_[0, boundaries], np.r_[boundaries, len(ordered_roles)]) if hi - lo > 1]


def cells_dataframe(corr, names, roles, order):
    """One row per cell of the heatmap, in the plotted order, with the colour the figure gives it."""
    cmap, norm = colormaps[CMAP_NAME], Normalize(vmin=VMIN, vmax=VMAX)
    ordered_roles = roles[order]
    multi = {r for r in np.unique(ordered_roles) if (ordered_roles == r).sum() > 1}

    rows = []
    for i, fi in enumerate(order):
        for j, fj in enumerate(order):
            c = corr[fi, fj]
            rows.append({
                'row': i + 1,
                'col': j + 1,
                'feature_row': names[fi],
                'feature_col': names[fj],
                'corr': c,
                'abs_corr': abs(c),
                'color_hex': to_hex(cmap(norm(c))),
                'role_row': roles[fi],
                'role_col': roles[fj],
                'in_role_block': roles[fi] == roles[fj] and roles[fi] in multi,
            })
    return pd.DataFrame(rows)


def matrix_dataframe(corr, names, order):
    """The correlations as a square matrix, rows and columns in the plotted order."""
    ordered_names = names[order]
    return pd.DataFrame(corr[np.ix_(order, order)], index=ordered_names, columns=ordered_names)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feature_type', choices=['structural', 'compositional', 'mixed'])
    parser.add_argument('--corr-threshold', type=float, default=0.5, help='Min |corr| for two features to share a role.')
    parser.add_argument('-o', '--out-prefix', type=Path, default=Path('corr_heatmap_origin'),
                        help='Prefix (path included) of the output files.')
    args = parser.parse_args()

    logreg = LogRegModelsNFeatures(args.feature_type)
    feature_names = get_feature_names(args.feature_type)
    X, y = load_features(args.feature_type)

    # `feature_roles` only reads the feature sets of the top models, so the fitted models are not loaded here.
    top_models = {i: {'features': fs} for i, fs in zip(logreg.model_inds, logreg.feature_sets)}
    df_roles, corr, abs_corr, leaf_order = feature_roles(top_models, X, feature_names, corr_threshold=args.corr_threshold)

    info = df_roles.sort_values('feature_index')  # same order as `corr`
    names, roles = info['feature_name'].to_numpy(), info['role'].to_numpy()
    order = heatmap_order(df_roles, leaf_order)
    blocks = role_blocks(roles[order])

    csv = args.out_prefix.with_suffix('.csv')
    matrix_csv = args.out_prefix.with_name(args.out_prefix.name + '_matrix.csv')
    notes_txt = args.out_prefix.with_name(args.out_prefix.name + '_notes.txt')

    df_cells = cells_dataframe(corr, names, roles, order)
    df_cells.to_csv(csv, index=False, float_format='%.10g')
    print(f'Saved the heatmap cells to {csv}  ({len(df_cells)} rows = {len(order)} x {len(order)})')

    df_matrix = matrix_dataframe(corr, names, order)
    df_matrix.to_csv(matrix_csv, index_label='feature', float_format='%.10g')
    print(f'Saved the correlation matrix to {matrix_csv}')

    outlined = {roles[order[lo]] for lo, hi in blocks}
    order_table = '\n'.join(f'{k + 1:>4}  {names[f]:<6} role {roles[f]}'
                            + ('' if roles[f] in outlined else '   (single-feature role, not outlined)')
                            for k, f in enumerate(order))
    block_table = '\n'.join(f'rows/cols {lo + 1}-{hi}  ({", ".join(names[order[lo:hi]])})' for lo, hi in blocks)
    n = len(order)
    notes_txt.write_text(NOTES.format(
        csv=csv.name, matrix_csv=matrix_csv.name, feature_type=args.feature_type, nmodels=logreg.nmodels,
        nfeatures=logreg.nfeatures, n=n, nsamples=X.shape[0], corr_threshold=args.corr_threshold,
        cmap=CMAP_NAME, vmin=VMIN, vmax=VMAX, outline_color=OUTLINE_COLOR, gap_color=GAP_COLOR,
        figsize=f'{0.32 * n + 6:.2f} x {0.32 * n + 1.5:.2f} in', order_table=order_table,
        block_table=block_table, first_feature=names[order[0]]))
    print(f'Saved the plotting notes to {notes_txt}')
