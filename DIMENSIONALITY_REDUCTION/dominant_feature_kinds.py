import pandas as pd
from logreg_models_n_features import LogRegModelsNFeatures


def dominant_kinds_with_feature_counts(logreg):
    """Returns the output of `LogRegModelsNFeatures.dominant_feature_kinds`, with two extra columns:
        - n_features: number of distinct features of the dominant kind in that model
        - features: names of those features."""
    dom = logreg.dominant_feature_kinds()
    df = logreg.fit_coefs_dataframe()

    kind_features = (
        df.groupby(['model_index', 'feature_kind'])['feature_name']
        .agg(n_features='nunique', features=lambda fns: sorted(fns.unique()))
        .reset_index()
    )
    return dom.merge(kind_features, on=['model_index', 'feature_kind'], how='left')


if __name__ == "__main__":

    feature_types = ['structural', 'compositional', 'mixed']

    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    # pd.set_option('display.max_colwidth', 80)

    for ft in feature_types:
        logreg = LogRegModelsNFeatures(ft)
        dom = dominant_kinds_with_feature_counts(logreg)

        print(f'\n========== {ft} ({len(dom)} models) ==========')
        # print(dom.head(), '\n')
        print(dom, '\n')
        print('-------------------------------------------')
        print('Number of models where each kind is dominant:')
        print(dom['feature_kind'].value_counts().to_string(), '\n')
        print('-------------------------------------------')
        print('Number of distinct features contributing to the dominant kind:')
        print(pd.crosstab(dom['feature_kind'], dom['n_features']).to_string(), '\n')
