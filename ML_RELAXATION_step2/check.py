#!/usr/bin/env python3

import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

def count_stts_per_mat(mat_npy, missing_npys):
    mat_id = mat_npy.stem.split('-')[1]
    try:
        stats_dict = np.load(mat_npy, allow_pickle=True)[()]['mat_id'][mat_id]
    except KeyError:
        stats_dict = np.load(mat_npy, allow_pickle=True)[()]['mat_id'][int(mat_id)]
    except FileNotFoundError:
        missing_npys.append(mat_npy)
        return 0

    relax_times, relax_iters = stats_dict.values()
    if isinstance(relax_times, np.ndarray):
        relax_times = relax_times[relax_times != 0]
        relax_iters = relax_iters[relax_iters != 0]

    return len(relax_iters)

##################################################

parent_dir = Path('/gpfs/groups/gc098/yy1098/ML_RELAXATION_step2_scaled')
stats_dir = parent_dir / 'MACE-OMAT_stats'

mats_n_stts = np.load(parent_dir / 'mat_nstts_sorted.npy') 

# hashtable to check nb of structures for a given matl
mat_stts_dict = {imat:nstts for imat, nstts in mats_n_stts}

ordered_mats = np.load(parent_dir / 'phase2-materials_ordered_by_nb_stts.npy').astype('int')

# hashtable associating mat id to its index in the ndarray used when submitting relaxations
indices_dict = {imat:k for k, imat in enumerate(ordered_mats)}

# hashtable associating missing mat id to its index in the ndarray used when submitting relaxations
missing = {}
missing_npys = []

nstts_tot = 0
nstts_relaxed_tot = 0

for imat, nstts in tqdm(mat_stts_dict.items()):
    mat_npy = stats_dir / f'stats_for_mat_id-{imat}.npy'    
    nstts_relaxed = count_stts_per_mat(mat_npy,missing_npys)
    if nstts_relaxed != nstts:
        missing[int(indices_dict[imat])] = {'mat_id':int(imat), 'nstts':int(nstts), 'nstts_relaxed': int(nstts_relaxed)}

    nstts_tot += nstts
    nstts_relaxed_tot += nstts_relaxed
    

print(f'# of missing structures =  {nstts_tot - nstts_relaxed_tot}')
print('-' * 50)
print('# of missing NPYs = ', len(missing_npys))
print('# of matls with missing structures = ', len(missing))

with open('missing.json', 'w') as fo:
    json.dump(missing, fo)

