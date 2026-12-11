import numpy as np
from logreg_models_n_features import LogRegModelsNFeatures



# Do the models with extremal fit coefs for nF/nCl match?

logreg_mixed = LogRegModelsNFeatures('mixed')
fc_df = logreg_mixed.fit_coefs_dataframe()
fc_df = fc_df.groupby(['model_index', 'feature_name'], as_index=False)[['fit_coefficient']].mean() #avg over folds; discard irrelevant columns
fd = logreg_mixed.features_dict()

ii_1 = fc_df[fc_df['feature_name'] == 'nLi'].sort_values(by='fit_coefficient')['model_index'].to_numpy()
ii_2 = fc_df[fc_df['feature_name'] == 'SDLC'].sort_values(by='fit_coefficient')['model_index'].to_numpy()

common_models = set(ii_1) & set(ii_2)
print(f'{len(common_models)} models in common:')
for imodel in common_models:
    print(f'{imodel}: ', fd[imodel]['feature_names'])
    print('2 rank = ', (ii_2 == imodel).nonzero()[0][0])
    print('1 rank = ', (ii_1 == imodel).nonzero()[0][0])


