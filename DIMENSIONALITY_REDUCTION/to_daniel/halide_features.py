import numpy as np
from pathlib import Path
from tqdm import tqdm
from universal_structure_opener import structure_opener
from features import StructureFeatures

######################################################################

oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals

######################################################################

def featurize_structures(mat_file): 
    stts = structure_opener(
        filename=str(mat_file),
        oxidation_dict=oxidation_dict,
        compressed=True)

    n_stts = len(stts)
    feature_vectors = np.zeros((n_stts, 20))

    for k, stt in tqdm(enumerate(stts), leave=False):
        sf = StructureFeatures(stt)
        feature_vectors[k,:] = sf.feature_vector()

    return feature_vectors

######################### MAIN #########################

NICO_DIR = Path('/gpfs/groups/gc098/yy1098')
RELAXED_STT_DIR = NICO_DIR / 'ML_RELAXATION_step2_scaled/MACE-OMAT'
CURRENT_DIR = NICO_DIR / 'DIMENSIONALITY_REDUCTION'
SAVE_DIR = CURRENT_DIR / 'halides_materials_features'

Path.mkdir(SAVE_DIR, exist_ok=True)

mat_ids = range(10100)

for mat_id in tqdm(mat_ids):
    mat_file = RELAXED_STT_DIR / f'MACE-OMAT_{mat_id}-structures-relaxed.txt.gz'
    feature_vectors = featurize_structures(mat_file)
    np.save(SAVE_DIR / f'mat-{mat_id}_features.py', feature_vectors)