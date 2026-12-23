"""Collect the 20 descriptors of the lowest-energy structure of each of the 399 candidates into Structures_featurized_all_anions_no_sigmas.csv."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

"""This script extracts the feature vectors of the structures whose conductivity we calculated,
and stores them in a new NPY file which is more convenient to work with."""

MAIN_DIR = Path('Test')
FEATURES_DIR = MAIN_DIR / 'DIMENSIONALITY_REDUCTION' / 'halides_materials_features'
ANALYSIS_DIR = MAIN_DIR / 'ML_IONIC_CONDUCTIVITY_step7' / 'MD_ANALYSIS'

summary_json = MAIN_DIR / 'Materials-summary_step6.json'
dat = json.load(open(summary_json))
candidates_file = MAIN_DIR / 'ML_IONIC_CONDUCTIVITY_step7' / '399_candidates.txt'
mat_ids = np.array([int(l.strip()) for l in candidates_file.open('r') if len(l.strip()) > 0])

Xfeatures = np.zeros((mat_ids.shape[0], 20))
for k, mat_id in tqdm(enumerate(mat_ids)):
    i_stt = dat['mat_id'][str(mat_id)]['min_stt_id']
    Xfeatures[k,:] = np.load(FEATURES_DIR / f'mat-{mat_id}_features.npy')[i_stt]

feature_names = ['AAV',
        'SDLC',
        'SDLI',
        'LBI',
        'LNC',
        'LLB',
        'SBI',
        'SNC',
        'AFC',
        'AASD',
        'VPA',
        'LASD',
        'LLSD',
        'ENS',
        'PF',
        'SPF',
        'SLPW',
        'SLPE',
        'RBI',
        'RNC']

df_new = pd.DataFrame({'mat_id': mat_ids} | {feature_name: feature_col for feature_name, feature_col in zip(feature_names, Xfeatures.T)})
df_new.to_csv(MAIN_DIR / 'DIMENSIONALITY_REDUCTION' / 'Structures_featurized_all_anions_no_sigmas.csv', index=False)




