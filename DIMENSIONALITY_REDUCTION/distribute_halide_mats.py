# Nico, Apr 09, 2026
# This script partitions the halide materials between feature extraction jobs, aiming for about
# 75k structures/job.

from pathlib import Path
import numpy as np

NICO_DIR = Path('/gpfs/groups/gc098/yy1098')
RELAX_DIR = NICO_DIR / 'ML_RELAXATION_step2_scaled'
CURRENT_DIR = NICO_DIR / 'DIMENSIONALITY_REDUCTION'
JOBLIST_DIR = CURRENT_DIR / 'job_mats_lists'

Path.mkdir(JOBLIST_DIR, exist_ok=True)

mat_stts = np.load(RELAX_DIR / 'mat_nstts_sorted.npy') 
nstts_per_job = 75000 # upper bound

nmats_target = mat_stts.shape[0]
nstts_target = mat_stts[:,1].sum()

nmats_tot = 0
nstts_tot = 0

job_imats = []
job_nstts = 0

job_id = 0

for mat_id, n_stts in mat_stts:
    new_nstts = job_nstts + n_stts
    if new_nstts < nstts_per_job:
        job_nstts = new_nstts
        job_imats.append(mat_id)
    else:
        job_dir = JOBLIST_DIR / f'job-{job_id}'
        Path.mkdir(job_dir, exist_ok=True)
        with open(job_dir / 'mat_ids.txt', 'w') as fo:
            fo.write('\n'.join(map(str, job_imats)))
        with open(job_dir / 'nstts_job.txt', 'w') as fo:
            fo.write(f'{job_nstts}') 

        job_imats = [mat_id]
        job_nstts = n_stts
        job_id += 1