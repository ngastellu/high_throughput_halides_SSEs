"""Build an HTML table (pastable into a .docx) listing the top-10 most used
features among all top-scoring 'mixed'-feature-type models, with their
average fit coefficient (over all models and CV folds) and the number of
models using each feature."""
import numpy as np
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names

FEATURE_TYPE = 'mixed'
N_TOP_FEATURES = 10
OUT_HTML = 'top10_features_table.html'


def build_table():
    lr = LogRegModelsNFeatures(FEATURE_TYPE)
    coefs_dict = lr.coefs_dict()
    all_feature_names = get_feature_names(FEATURE_TYPE)

    top_features = lr.feature_counter.most_common(N_TOP_FEATURES)

    rows = []
    for ifeature, nmodels_using in top_features:
        feature_name = all_feature_names[ifeature]
        coefs = np.hstack([
            sub_dict[feature_name]
            for sub_dict in coefs_dict.values()
            if feature_name in sub_dict
        ])
        rows.append((feature_name, coefs.mean(), nmodels_using))
    return rows


def write_html(rows, out_path=OUT_HTML):
    html = ['<table border="1" cellspacing="0" cellpadding="4">']
    html.append(
        '<tr><th>Feature</th><th>Average fit coefficient</th>'
        '<th># models using feature</th></tr>'
    )
    for feature_name, avg_coef, nmodels_using in rows:
        html.append(
            f'<tr><td>{feature_name}</td><td>{avg_coef:.3f}</td>'
            f'<td>{nmodels_using}</td></tr>'
        )
    html.append('</table>')

    with open(out_path, 'w') as fo:
        fo.write('\n'.join(html))


if __name__ == '__main__':
    rows = build_table()
    write_html(rows)
    for r in rows:
        print(r)
