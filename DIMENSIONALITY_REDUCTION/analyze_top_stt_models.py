from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from qcnico.plt_utils import setup_tex
from logreg_models_n_features import LogRegModelsNFeatures, plot_fit_coef_distribution, get_feature_names


feature_type = 'structural'
all_feature_names = get_feature_names(feature_type)

logreg_stt = LogRegModelsNFeatures(feature_type)


all_coefs_dict = logreg_stt.coefs_dict()
all_coefs_var_dict = logreg_stt.coefs_var_dict()

setup_tex()

for imodel, coefs_dict in all_coefs_dict.items():
    feature_names = coefs_dict.keys()
    fit_coefs = np.vstack(list(coefs_dict.values())).T
    print(f'{feature_names = }')
    print(f'{fit_coefs = }')
    plot_fit_coef_distribution(fit_coefs, feature_names,show_xlabel=True)
    plt.show()


icommon = logreg_stt.common_features_to_all()[0]

other_features = []
for ifeatures in logreg_stt.feature_sets:
    print((ifeatures != icommon).nonzero())
    other_features.append(all_feature_names[ifeatures[(ifeatures != icommon)][0]])

# need to rename this function
# plot_fit_coef_distribution(logreg_stt.instabilities().T, other_features)
