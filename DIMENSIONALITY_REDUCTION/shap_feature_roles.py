import argparse
from pathlib import Path
from itertools import combinations
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import fisher_exact
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from shap_distributions import load_features, linear_shap_values
from qcnico.plt_utils import setup_tex

"""Discriminates between the (equally accurate) top-scoring logistic regression models of a given feature type, and identifies
which features/feature groups play interchangeable roles across them.

1. Model ranking: every top model has the same LOO accuracy, but its LOO predicted probabilities differ. Fold k of each saved CV-set
   held out sample k (LeaveOneOut), so the held-out probabilities are recovered from the saved models and scored with the log-loss and
   Brier score. Bootstrapping over samples gives rank uncertainties and the probability that each model is the best one.

2. Swap analysis (SHAP): for every pair of top models (A, B), the features in A but not B (`out`) and in B but not A (`in`) are
   compared through their summed, fold-averaged SHAP values g_A = sum_{f in out} phi^A_f and g_B = sum_{f in in} phi^B_f.
   corr(g_A, g_B) ~ 1 means the swapped feature groups affect the log-odds of the same materials in the same direction; the concordance
   CCC(g_A, g_B) ~ 1 additionally requires contributions of the same size, i.e. the swapped groups play the same role. Low concordance
   means the swap is compensated by changes to the coefficients of the shared features (see `logit_diff_std`). Swaps that only work as groups (e.g. {nLi, nF} <-> {nCl}) reveal features that act together.

3. Feature roles: hierarchical clustering of the features used by the top models. NB: for a linear model, phi_f is an affine function
   of x_f, so |corr(phi_a, phi_b)| = |corr(x_a, x_b)|; the clustering is therefore done on feature correlations directly. It gives
   context for the swap analysis, which is the part that actually depends on the fit coefficients.

4. Role evidence: for every pair of features, combines (i) same cluster, (ii) mutual exclusivity across top models (vs. chance), and (iii) direct
   1-for-1 swaps with high SHAP concordance into a verdict (see `role_pair_evidence`). Features are only called substitutes when all
   three agree: correlation alone misses complementary pairs, exclusivity alone mistakes separate families of models for a shared role,
   and a single low-concordance swap is a model reorganization rather than a substitution. Roles used by every top model are flagged as
   required.
"""


def loo_probabilities(models, X_s):
    """Held-out P(y=1) of each sample, assuming `models[k]` was trained with sample k left out (sklearn's LeaveOneOut)."""
    if len(models) != X_s.shape[0]:
        raise ValueError(f'Expected one LOO model per sample; got {len(models)} models for {X_s.shape[0]} samples.')
    return np.array([m.predict_proba(X_s[k:k+1])[0, 1] for k, m in enumerate(models)])


def load_top_models(logreg, X, background='train'):
    """Returns a dict {model_index: {'features', 'p_loo', 'phi'}}, where `phi` are the fold-averaged SHAP values
    (shape (n_samples, n_features))."""
    out = {}
    for imodel, features in zip(logreg.model_inds, logreg.feature_sets):
        models = joblib.load(logreg.datadir / f'model-{imodel}' / 'models.joblib')
        X_s = X[:, features]
        out[imodel] = {
            'features': features,
            'p_loo': loo_probabilities(models, X_s),
            'phi': linear_shap_values(models, X_s, background=background).mean(axis=0),
        }
    return out


def rank_models(top_models, y, n_boot=1000, seed=0, eps=1e-15):
    """DataFrame of LOO scores for each model, sorted by log-loss, with bootstrapped rank statistics."""
    model_inds = np.array(list(top_models.keys()))
    P = np.clip(np.vstack([top_models[i]['p_loo'] for i in model_inds]), eps, 1 - eps)  # shape (n_models, n_samples)
    log_losses = -(y * np.log(P) + (~y) * np.log(1 - P))
    brier = (P - y) ** 2

    rng = np.random.default_rng(seed)
    nsamples = y.shape[0]
    boot_ranks = np.zeros((n_boot, model_inds.shape[0]), dtype='int')
    for b in range(n_boot):
        ii = rng.integers(0, nsamples, nsamples)
        boot_ranks[b] = np.argsort(np.argsort(log_losses[:, ii].mean(axis=1)))

    df = pd.DataFrame({
        'model_index': model_inds,
        'loo_accuracy': ((P >= 0.5) == y).mean(axis=1),
        'loo_log_loss': log_losses.mean(axis=1),
        'loo_brier': brier.mean(axis=1),
        'boot_rank_median': np.median(boot_ranks, axis=0),
        'boot_rank_2.5%': np.percentile(boot_ranks, 2.5, axis=0),
        'boot_rank_97.5%': np.percentile(boot_ranks, 97.5, axis=0),
        'p_best': (boot_ranks == 0).mean(axis=0),
    })
    return df.sort_values('loo_log_loss').reset_index(drop=True)


def swap_analysis(top_models, feature_names):
    """One row per pair of top models, comparing the SHAP contributions of the features that differ between them."""
    rows = []
    for ia, ib in combinations(top_models.keys(), 2):
        fa, fb = list(top_models[ia]['features']), list(top_models[ib]['features'])
        out_ = [f for f in fa if f not in fb]
        in_ = [f for f in fb if f not in fa]
        g_a = top_models[ia]['phi'][:, [fa.index(f) for f in out_]].sum(axis=1)
        g_b = top_models[ib]['phi'][:, [fb.index(f) for f in in_]].sum(axis=1)
        corr = np.corrcoef(g_a, g_b)[0, 1] if g_a.std() > 0 and g_b.std() > 0 else np.nan
        concordance = 2 * np.cov(g_a, g_b, bias=True)[0, 1] / (g_a.var() + g_b.var() + (g_a.mean() - g_b.mean()) ** 2)  # Lin's CCC

        # Canonical (order-independent) labelling of the swap
        names_out = tuple(sorted(feature_names[f] for f in out_))
        names_in = tuple(sorted(feature_names[f] for f in in_))
        group_1, group_2 = sorted([names_out, names_in])
        rows.append({
            'model_a': ia,
            'model_b': ib,
            'group_1': ' + '.join(group_1),
            'group_2': ' + '.join(group_2),
            'n_swapped': len(out_),
            'shap_corr': corr,
            'shap_concordance': concordance,
            'shap_std_a': g_a.std(),
            'shap_std_b': g_b.std(),
            # log-odds disagreement between the two models, after all compensations (incl. shared-feature coefficient changes)
            'logit_diff_std': (top_models[ia]['phi'].sum(axis=1) - top_models[ib]['phi'].sum(axis=1)).std(),
        })
    return pd.DataFrame(rows)


def summarize_swaps(df_pairs, max_swapped=2):
    """Aggregate model pairs by swap (group_1 <-> group_2), keeping swaps of at most `max_swapped` features per side."""
    df = df_pairs[df_pairs['n_swapped'] <= max_swapped]
    summary = df.groupby(['group_1', 'group_2', 'n_swapped'], as_index=False).agg(
        n_pairs=('shap_corr', 'size'),
        shap_corr_median=('shap_corr', 'median'),
        frac_positive_corr=('shap_corr', lambda c: (c > 0).mean()),
        shap_concordance_median=('shap_concordance', 'median'),
        shap_std_mean=('shap_std_a', 'mean'),
        logit_diff_std_mean=('logit_diff_std', 'mean'),
    )
    return summary.sort_values(['n_swapped', 'n_pairs', 'shap_concordance_median'], ascending=[True, False, False]).reset_index(drop=True)


def feature_roles(top_models, X, feature_names, corr_threshold=0.5):
    """Cluster the features used by the top models into roles (average linkage on 1 - |corr|).
    Returns a DataFrame (one row per feature), the corr matrix, the |corr| matrix and the leaf ordering."""
    used = np.unique(np.concatenate([m['features'] for m in top_models.values()]))
    corr = np.corrcoef(X[:, used].T)
    abs_corr = np.abs(corr)
    dist = squareform(1 - abs_corr, checks=False).clip(min=0)
    Z = linkage(dist, method='average')
    roles = fcluster(Z, t=1 - corr_threshold, criterion='distance')
    counts = np.array([sum(f in m['features'] for m in top_models.values()) for f in used])
    df = pd.DataFrame({
        'feature_name': [feature_names[f] for f in used],
        'feature_index': used,
        'role': roles,
        'n_models': counts,
    }).sort_values(['role', 'n_models'], ascending=[True, False]).reset_index(drop=True)
    return df, corr, abs_corr, leaves_list(Z)


def feature_membership(top_models, used):
    """Boolean array of shape (n_models, len(used)); entry (i, j) is True if top model i uses feature used[j]."""
    return np.array([[f in m['features'] for f in used] for m in top_models.values()])


def role_summary(top_models, df_roles):
    """One row per role: its members, how many top models use at least one / more than one of them, and whether it is required
    (i.e. used by every top model)."""
    used = np.sort(df_roles['feature_index'].to_numpy())
    M = feature_membership(top_models, used)
    role_of = df_roles.set_index('feature_index').loc[used, 'role'].to_numpy()
    rows = []
    for role, df_r in df_roles.groupby('role'):
        n_members_per_model = M[:, role_of == role].sum(axis=1)
        rows.append({
            'role': role,
            'members': ', '.join(df_r['feature_name']),
            'n_models_any': int((n_members_per_model > 0).sum()),
            'n_models_multiple': int((n_members_per_model > 1).sum()),
            'required': bool(np.all(n_members_per_model > 0)),
        })
    return pd.DataFrame(rows).sort_values('n_models_any', ascending=False).reset_index(drop=True)


def role_pair_evidence(top_models, df_roles, abs_corr, df_pairs, alpha=0.05, min_concordance=0.8, min_swaps=2):
    """One row per pair of features used by the top models, combining the three lines of evidence for two features sharing a role:
        1. correlation: same `feature_roles` cluster (and |corr|);
        2. mutual exclusivity: how often top models use both (`both`), compared to the number expected if the two features were picked
           independently (`both_expected` = n_a * n_b / n_models). `exclusivity_pvalue` (`cooccurrence_pvalue`) is the one-sided Fisher
           exact test p-value for `both` being lower (higher) than chance. Comparing to chance matters: two rare features almost never
           co-occur anyway.
        3. direct swaps: 1-for-1 swaps between pairs of top models in `df_pairs`, with their median SHAP concordance.
    The `verdict` column is (first matching rule wins):
        - 'substitutes': same cluster, >= min_swaps direct swaps with median concordance >= min_concordance, and used together less
           often than chance;
        - 'swap reorganizes model': direct swaps exist but have low concordance (the other coefficients compensate);
        - 'likely substitutes (weak swap evidence)': same cluster and significantly exclusive (p < alpha), but too few direct swaps
           to confirm;
        - 'complementary': same cluster, but used together significantly more often than chance (p < alpha), so each contributes
           something the other does not;
        - 'different model families': significantly exclusive, but in different clusters and never swapped directly;
        - 'inconclusive': none of the above."""
    used = np.sort(df_roles['feature_index'].to_numpy())  # same order as `abs_corr`
    M = feature_membership(top_models, used)
    info = df_roles.set_index('feature_index').loc[used]
    names, role_of = info['feature_name'].to_numpy(), info['role'].to_numpy()

    single_swaps = df_pairs[df_pairs['n_swapped'] == 1].groupby(['group_1', 'group_2'])

    rows = []
    for a, b in combinations(range(len(used)), 2):
        A, B = M[:, a], M[:, b]
        n_a, n_b, n_both = A.sum(), B.sum(), (A & B).sum()
        n_only_a, n_only_b, n_neither = (A & ~B).sum(), (B & ~A).sum(), (~A & ~B).sum()
        both_expected = n_a * n_b / M.shape[0]
        table = [[n_both, n_only_a], [n_only_b, n_neither]]
        exclusivity_pvalue = fisher_exact(table, alternative='less').pvalue
        cooccurrence_pvalue = fisher_exact(table, alternative='greater').pvalue
        same_role = role_of[a] == role_of[b]
        exclusive = exclusivity_pvalue < alpha

        key = tuple(sorted([names[a], names[b]]))
        if key in single_swaps.groups:
            sw = single_swaps.get_group(key)
            n_swaps = len(sw)
            concordance = sw['shap_concordance'].median()
            shap_std = np.median(np.concatenate([sw['shap_std_a'], sw['shap_std_b']]))
            logit_diff_std = sw['logit_diff_std'].median()
        else:
            n_swaps, concordance, shap_std, logit_diff_std = 0, np.nan, np.nan, np.nan

        if same_role and n_swaps >= min_swaps and concordance >= min_concordance and n_both < both_expected:
            verdict = 'substitutes'
        elif n_swaps > 0 and concordance < min_concordance:
            verdict = 'swap reorganizes model'
        elif same_role and exclusive:
            verdict = 'likely substitutes (weak swap evidence)'
        elif same_role and cooccurrence_pvalue < alpha:
            verdict = 'complementary'
        elif exclusive and n_swaps == 0 and not same_role:
            verdict = 'different model families'
        else:
            verdict = 'inconclusive'

        rows.append({
            'feature_a': names[a],
            'feature_b': names[b],
            'same_role': same_role,
            'abs_corr': abs_corr[a, b],
            'only_a': int(n_only_a),
            'only_b': int(n_only_b),
            'both': int(n_both),
            'neither': int(n_neither),
            'both_expected': both_expected,
            'exclusivity_pvalue': exclusivity_pvalue,
            'cooccurrence_pvalue': cooccurrence_pvalue,
            'n_direct_swaps': n_swaps,
            'swap_concordance': concordance,
            'swap_shap_std': shap_std,
            'swap_logit_diff_std': logit_diff_std,
            'verdict': verdict,
        })

    verdict_order = ['substitutes', 'likely substitutes (weak swap evidence)', 'complementary', 'swap reorganizes model',
                     'different model families', 'inconclusive']
    df = pd.DataFrame(rows)
    df['verdict'] = pd.Categorical(df['verdict'], categories=verdict_order, ordered=True)
    return df.sort_values(['verdict', 'n_direct_swaps', 'exclusivity_pvalue', 'abs_corr'],
                          ascending=[True, False, True, False]).reset_index(drop=True)


def plot_model_ranking(df_rank, ax=None, show=True):
    if ax is None:
        fig, ax = plt.subplots()
    x = np.arange(df_rank.shape[0])
    ax.errorbar(x, df_rank['boot_rank_median'],
                yerr=[df_rank['boot_rank_median'] - df_rank['boot_rank_2.5%'], df_rank['boot_rank_97.5%'] - df_rank['boot_rank_median']],
                fmt='o', ms=3, lw=0.8, c='#EC1557')
    ax.set_xlabel('Model (sorted by LOO log-loss)')
    ax.set_ylabel('Bootstrapped rank (95\\% CI)')
    if show:
        plt.show()


VERDICT_CODES = {'substitutes': 'S', 'likely substitutes (weak swap evidence)': 's', 'complementary': 'C', 'different model families': 'F'}


def plot_role_heatmap(corr, df_roles, order, df_evidence=None, annotate=('S', 's', 'C'), outline_color='#EC1557', ax=None, show=True):
    """corr heatmap of the features used by the top models, grouped by role: each multi-feature role is outlined and set apart by
    gaps. Tiles are colored by the signed correlation, but the role grouping and leaf `order` are expected to have been computed
    from |corr| (see `feature_roles`). If `df_evidence` (from `role_pair_evidence`) is given, the upper triangle is annotated with
    the verdict codes in `annotate` (see `VERDICT_CODES`; 'F' is left out by default since it concerns pairs in different roles and
    clutters the plot)."""
    abs_corr = np.abs(corr)
    if ax is None:
        n = corr.shape[0]
        fig, ax = plt.subplots(figsize=(0.32 * n + 6, 0.32 * n + 1.5), dpi=300)

    names = df_roles.sort_values('feature_index')['feature_name'].to_numpy()  # same order as `corr`
    roles = df_roles.sort_values('feature_index')['role'].to_numpy()

    # Leaf order, made contiguous by role (roles ordered by where they first appear in the dendrogram)
    leaf_pos = np.empty(len(order), dtype='int')
    leaf_pos[order] = np.arange(len(order))
    first_pos = {r: leaf_pos[roles == r].min() for r in np.unique(roles)}
    order = sorted(range(len(order)), key=lambda i: (first_pos[roles[i]], leaf_pos[i]))
    ordered_roles = roles[order]

    ax.imshow(corr[np.ix_(order, order)], cmap='RdBu_r', vmin=-1, vmax=1)
    cbar = plt.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("$\\mathrm{corr}(x_j, x_{j'})$",size=30)

    # Multi-feature roles: gaps on either side, and an outline around the block
    boundaries = np.flatnonzero(ordered_roles[1:] != ordered_roles[:-1]) + 1
    blocks = [(lo, hi) for lo, hi in zip(np.r_[0, boundaries], np.r_[boundaries, len(order)]) if hi - lo > 1]
    for b in {edge for block in blocks for edge in block} - {0, len(order)}:
        ax.axhline(b - 0.5, c='white', lw=2.5)
        ax.axvline(b - 0.5, c='white', lw=2.5)
    for lo, hi in blocks:
        ax.add_patch(plt.Rectangle((lo - 0.5, lo - 0.5), hi - lo, hi - lo, fill=False, ec=outline_color, lw=3.0, zorder=3))

    # Verdict of each pair, in the upper triangle
    if df_evidence is not None:
        codes = {v: c for v, c in VERDICT_CODES.items() if c in annotate}
        pos = {names[i]: k for k, i in enumerate(order)}
        for fa, fb, verdict in zip(df_evidence['feature_a'], df_evidence['feature_b'], df_evidence['verdict']):
            if verdict not in codes:
                continue
            i, j = sorted([pos[fa], pos[fb]])
            dark = abs_corr[order[i], order[j]] > 0.6
            ax.text(j, i, codes[verdict], ha='center', va='center', fontsize=8, color='white' if dark else 'black')
        legend = {'S': 'substitutes', 's': 'likely substitutes', 'C': 'complementary', 'F': 'different model families'}
        ax.text(1.0, -0.08, ', '.join(f'{c}: {legend[c]}' for c in annotate), transform=ax.transAxes, ha='right', va='top', fontsize=9)

    ax.set_xticks(range(len(order)), labels=names[order], rotation=90,size=25)
    ax.set_yticks(range(len(order)), labels=names[order],size=25)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.savefig('corr_heatmap.png')
    if show:
        plt.show()


# Edge color/style carries the verdict (the thing this plot is about); node fill stays neutral since role grouping
# is already encoded redundantly by cluster position (and is non-essential outline, see `_role_cluster_layout`/`plot_role_graph`).
EDGE_STYLE = {
    'substitutes': dict(color='#2a78d6', ls='-', lw=2.4, alpha=0.9),
    'likely substitutes (weak swap evidence)': dict(color='#2a78d6', ls=':', lw=1.6, alpha=0.55),
    'complementary': dict(color='#e34948', ls='--', lw=2.0, alpha=0.85),
    'different model families': dict(color='#898781', ls='-.', lw=1.2, alpha=0.5),
}
EDGE_LEGEND_LABELS = {
    'substitutes': 'substitutes (strong evidence)',
    'likely substitutes (weak swap evidence)': 'substitutes (weak evidence)',
    'complementary': 'complementary',
    'different model families': 'different model families',
}


def _role_cluster_layout(df_roles, cluster_radius=1.0, max_local_radius=0.4):
    """Places each feature on a unit disc: roles are spaced evenly around a circle of radius `cluster_radius`
    (so substitute cliques within a role can be seen clustering together), and the members of each role are placed
    on a smaller circle around their role's center (a singleton role sits exactly at its center). Returns
    {feature_name: (x, y)}."""
    role_order = sorted(df_roles['role'].unique())
    n_roles = len(role_order)
    pos = {}
    for k, role in enumerate(role_order):
        angle = 2 * np.pi * k / n_roles if n_roles > 1 else 0.0
        cx, cy = (cluster_radius * np.cos(angle), cluster_radius * np.sin(angle)) if n_roles > 1 else (0.0, 0.0)
        members = df_roles.loc[df_roles['role'] == role, 'feature_name'].tolist()
        n_members = len(members)
        local_r = 0.0 if n_members == 1 else min(max_local_radius, 0.12 + 0.03 * n_members)
        for j, f in enumerate(members):
            a = 2 * np.pi * j / n_members
            pos[f] = (cx + local_r * np.cos(a), cy + local_r * np.sin(a))
    return pos


def plot_role_graph(df_roles, df_evidence, edge_verdicts=('substitutes', 'likely substitutes (weak swap evidence)', 'complementary'),
                     ax=None, show=True):
    """Node-link view of `role_pair_evidence`: one node per feature used by the top models, grouped by role
    (`_role_cluster_layout` clusters each role spatially, so role identity doesn't rely on node color at all) with
    an edge for every pair whose verdict is in `edge_verdicts`, styled by type (see `EDGE_STYLE`): substitutes in
    blue (solid = strong evidence, dotted = weak), complementary in dashed red. All three default verdicts are
    same-role pairs (`role_pair_evidence` only calls a pair 'complementary' within one correlation cluster), so
    edges stay inside a role's circle: a role that forms a tight clique of blue edges is a group of near-
    interchangeable features, while a red edge inside a role marks members that are correlated but still each
    contribute separately (dropping both in favor of one hurts the model). Add 'different model families' to
    `edge_verdicts` to also draw the (much noisier) cross-role edges. Complements `plot_role_heatmap`, which gives
    the exact correlation/evidence values this plot only shows the shape of."""
    if ax is None:
        n = df_roles.shape[0]
        fig, ax = plt.subplots(figsize=(max(6, 0.35 * n), max(6, 0.35 * n)))

    pos = _role_cluster_layout(df_roles)

    # Faint, non-data-ink outline around each multi-feature role, so grouping reads without spending a color channel
    for role, df_r in df_roles.groupby('role'):
        members = df_r['feature_name'].tolist()
        if len(members) < 2:
            continue
        xs, ys = zip(*(pos[f] for f in members))
        cx, cy = np.mean(xs), np.mean(ys)
        r = max(np.hypot(np.array(xs) - cx, np.array(ys) - cy).max() + 0.09, 0.12)
        ax.add_patch(plt.Circle((cx, cy), r, fill=False, ec='#c3c2b7', ls=(0, (3, 2)), lw=1.0, zorder=0))

    for _, row in df_evidence.iterrows():
        if row['verdict'] not in edge_verdicts or row['feature_a'] not in pos or row['feature_b'] not in pos:
            continue
        (x0, y0), (x1, y1) = pos[row['feature_a']], pos[row['feature_b']]
        ax.plot([x0, x1], [y0, y1], zorder=1, **EDGE_STYLE[row['verdict']])

    names = df_roles['feature_name'].tolist()
    xs = [pos[f][0] for f in names]
    ys = [pos[f][1] for f in names]
    ax.scatter(xs, ys, s=110, facecolors='white', edgecolors='#52514e', linewidths=1.2, zorder=2)
    for f in names:
        x, y = pos[f]
        ax.annotate(f, (x, y), xytext=(0, 8), textcoords='offset points', ha='center', va='bottom', fontsize=9,
                    fontweight='bold', color='#0b0b0b', zorder=3,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))

    handles = [Line2D([0], [0], label=EDGE_LEGEND_LABELS[v], **EDGE_STYLE[v]) for v in edge_verdicts if v in EDGE_STYLE]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=len(handles), frameon=False, fontsize=9)

    ax.set_aspect('equal')
    ax.axis('off')
    if show:
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('feature_type', choices=['structural', 'compositional', 'mixed'])
    parser.add_argument('-b', '--background', choices=['train', 'full'], default='train')
    parser.add_argument('--n-boot', type=int, default=1000, help='Number of bootstrap resamples for the model ranking.')
    parser.add_argument('--corr-threshold', type=float, default=0.5, help='Min |corr| for two features to share a role.')
    parser.add_argument('--max-swapped', type=int, default=2, help='Max number of features per side in the swap summary.')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='Significance level of the Fisher exact tests for two features being used together less/more often than chance.')
    parser.add_argument('--min-concordance', type=float, default=0.8, help='Min median SHAP concordance of direct swaps between substitutes.')
    parser.add_argument('--min-swaps', type=int, default=2, help='Min number of direct 1-for-1 swaps needed to confirm two substitutes.')
    parser.add_argument('--n-print', type=int, default=30, help='Max number of rows printed per table.')
    parser.add_argument('-o', '--save-dir', type=Path, default=None, help='Directory in which to save the output tables as CSVs.')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()

    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 20)

    logreg = LogRegModelsNFeatures(args.feature_type)
    feature_names = get_feature_names(args.feature_type)
    X, y = load_features(args.feature_type)
    top_models = load_top_models(logreg, X, background=args.background)

    df_rank = rank_models(top_models, y, n_boot=args.n_boot)
    df_rank['features'] = [', '.join(feature_names[f] for f in top_models[i]['features']) for i in df_rank['model_index']]
    print(f'\n=== Model ranking ({len(top_models)} top {args.feature_type} models) ===')
    print(df_rank.head(args.n_print).to_string())

    df_pairs = swap_analysis(top_models, feature_names)
    df_swaps = summarize_swaps(df_pairs, max_swapped=args.max_swapped)
    print(f'\n=== Feature swaps between top models (<= {args.max_swapped} features per side; {len(df_swaps)} distinct swaps) ===')
    print(df_swaps.head(args.n_print).to_string())

    df_roles, corr, abs_corr, order = feature_roles(top_models, X, feature_names, corr_threshold=args.corr_threshold)
    print(f'\n=== Feature roles (|corr| >= {args.corr_threshold}) ===')
    for role, df_r in df_roles.groupby('role'):
        print(f'Role {role}: ' + ', '.join(f'{fn} ({n})' for fn, n in zip(df_r['feature_name'], df_r['n_models'])))

    df_role_summary = role_summary(top_models, df_roles)
    print(f'\n=== Role usage ({len(top_models)} top models) ===')
    print(df_role_summary.to_string())

    df_evidence = role_pair_evidence(top_models, df_roles, abs_corr, df_pairs, alpha=args.alpha,
                                     min_concordance=args.min_concordance, min_swaps=args.min_swaps)
    informative = df_evidence[df_evidence['same_role'] | (df_evidence['n_direct_swaps'] > 0)
                              | (df_evidence['verdict'] == 'different model families')]
    print(f'\n=== Pairwise role evidence (pairs in the same cluster, swapped directly, or from different model families) ===')
    for verdict, df_v in informative.groupby('verdict', observed=True):
        print(f'\n--- {verdict} ({len(df_v)} pairs) ---')
        print(df_v.drop(columns='verdict').head(args.n_print).to_string(index=False))

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        df_rank.to_csv(args.save_dir / f'{args.feature_type}_model_ranking.csv', index=False)
        df_pairs.to_csv(args.save_dir / f'{args.feature_type}_swap_pairs.csv', index=False)
        df_swaps.to_csv(args.save_dir / f'{args.feature_type}_swap_summary.csv', index=False)
        df_roles.to_csv(args.save_dir / f'{args.feature_type}_feature_roles.csv', index=False)
        df_role_summary.to_csv(args.save_dir / f'{args.feature_type}_role_summary.csv', index=False)
        df_evidence.to_csv(args.save_dir / f'{args.feature_type}_role_pair_evidence.csv', index=False)
        print(f'\nSaved tables to {args.save_dir}')

    if not args.no_plots:
        setup_tex()
        plot_model_ranking(df_rank, show=False)
        plt.title(f'Top {args.feature_type} models')
        plt.show()

        plot_role_heatmap(corr, df_roles, order, df_evidence=df_evidence, annotate=(), show=False)
        # plt.title(f'Features used by top {args.feature_type} models')
        plt.show()

        plot_role_graph(df_roles, df_evidence, show=False)
        plt.title(f'Feature role relationships ({args.feature_type})')
        plt.show()
