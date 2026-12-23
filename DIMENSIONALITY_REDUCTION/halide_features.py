"""Compute the descriptors of all structures of each of the 399 candidates (full anion sublattice) and save them as mat-<mat_id>_features.npy."""

import numpy as np
from pathlib import Path
from tqdm import tqdm
from universal_structure_opener import structure_opener
from features import StructureFeatures

oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals

def featurize_structures(mat_file):
    stts = structure_opener(
        filename=str(mat_file),
        oxidation_dict=oxidation_dict,
        compressed=True)
    n_stts = len(stts)
    feature_vectors = np.zeros((n_stts, 20))
    for k, stt in tqdm(enumerate(stts), leave=False):
        sf = StructureFeatures(stt, all_anions=True)
        feature_vectors[k,:] = sf.feature_vector()
    return feature_vectors

######################### MAIN #########################
MAIN_DIR = Path('Test')
RELAXED_STT_DIR = MAIN_DIR / 'ML_RELAXATION_step2/MACE-OMAT'
CURRENT_DIR = MAIN_DIR / 'DIMENSIONALITY_REDUCTION'
SAVE_DIR = CURRENT_DIR / 'halides_materials_features'

Path.mkdir(SAVE_DIR, exist_ok=True, parents=True)
# Only the materials selected for the MD step (candidates written by ML_IONIC_CONDUCTIVITY_step7/0_apply_filters.py) are featurized
candidates_file = MAIN_DIR / 'ML_IONIC_CONDUCTIVITY_step7' / '399_candidates.txt'
mat_ids = [int(l.strip()) for l in candidates_file.open('r') if len(l.strip()) > 0]
for mat_id in tqdm(mat_ids):
    mat_file = RELAXED_STT_DIR / f'MACE-OMAT_{mat_id}-structures-relaxed.txt.gz'
    feature_vectors = featurize_structures(mat_file)
    np.save(SAVE_DIR / f'mat-{mat_id}_features.npy', feature_vectors)




