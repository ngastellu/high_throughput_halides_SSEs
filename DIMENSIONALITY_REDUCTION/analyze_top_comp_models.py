import numpy as np
import pandas as pd
from logreg_models_n_features import LogRegModelsNFeatures, get_feature_names
from qcnico.plt_utils import setup_tex, fiddle_plot

logreg_comp = LogRegModelsNFeatures('compositional')

split_common_features_by_model = True

setup_tex()


if split_common_features_by_model:
    all_feature_names = get_feature_names(logreg_comp.feature_type)
    common_ifeatures = logreg_comp.common_features_to_all()
    common_features = {all_feature_names[i] for i in common_ifeatures}
    all_coefs_dicts = logreg_comp.coefs_dict()

    # Plot common coefs, split by model
    common_coefs_dict = {}
    other_coefs_dict = {}
    for imodel, coefs_dict in all_coefs_dicts.items():
        for fn, coef_arr in coefs_dict.items():
            if fn in common_features:
                common_coefs_dict[f'{fn}-{imodel}'] = coef_arr
            else:
                other_coefs_dict[fn] = coef_arr

    df = pd.DataFrame({k: v for k, v in sorted(common_coefs_dict.items())})

    fiddle_plot(df, xlabel='Feature', ylabel='Fit coef', title='Features common to all top-scoring models')

else:
    common_coefs_dict = logreg_comp.concatenate_common_feature_coefs()
    df = pd.DataFrame(common_coefs_dict)
    fiddle_plot(df, title='Features common to all top-scoring compositional models')

df = pd.DataFrame(other_coefs_dict)
fiddle_plot(df, xlabel='Feature $f$', ylabel='Fit coefficient $\\theta_f$', title='Non-shared features')