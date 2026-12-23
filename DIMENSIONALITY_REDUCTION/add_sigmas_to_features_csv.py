"""Add the M3GNet conductivities (Previous_results_M3GNet_sigmas.csv, -1 where no MD was run) to Structures_featurized_full_anion_sublattice.csv; output read by the logistic-regression scripts."""

import pandas as pd

def extract_data_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    df = df.loc[:, ['Material', 'sigma_300K_M3GNet']]
    material_ids = df['Material'].to_numpy().astype('int')
    sigmas = df['sigma_300K_M3GNet'].to_numpy().astype('float')
    return material_ids, sigmas


df = pd.read_csv('Test/DIMENSIONALITY_REDUCTION/Structures_featurized_full_anion_sublattice.csv')
sigmas_csv = 'Test/DIMENSIONALITY_REDUCTION/Previous_results_M3GNet_sigmas.csv'
candidate_ids, MD_sigmas = extract_data_from_csv(sigmas_csv)

# Build a mapping from candidate_ids to sigmas_md
sigma_map = pd.Series(MD_sigmas, index=candidate_ids)
df['sigmas_300K_M3GNet'] = df['Mat_ID'].map(sigma_map).fillna(-1)

# Saved WITH an index column on purpose: utils_logistic_regression.parse_data reads the features as iloc[:,4:-1]
df.to_csv('Test/DIMENSIONALITY_REDUCTION/Structures_featurized_sigmas_full_anion_sublattice.csv')




