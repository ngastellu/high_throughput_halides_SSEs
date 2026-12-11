# Nico, Apr 09, 2026
# This script concatenates structures associated with a few different materials,
# distributes them over MPI processes, and computes/saves their feature vectors.

from pathlib import Path
import os
from time import perf_counter
import numpy as np
from tqdm import tqdm
from mpi4py import MPI
from universal_structure_opener import structure_opener
from features import StructureFeatures

######################################################################
def featurize_structure(stt):
    start = perf_counter()
    sf = StructureFeatures(stt)
    feature_vector = sf.feature_vector()
    end = perf_counter()
    vec_time = end-start
    return feature_vector, vec_time
######################################################################
def distribute_stts(n_stts, nprocs, rank):
    """Determines indices of structures that will be relaxed by process nb. `rank`. Tries to
    balance computational load evenly between all processes."""
    m = n_stts // nprocs
    r = n_stts % nprocs

    if r == 0:
        return np.arange(rank*m, (rank+1)*m, dtype='int')
    else: # If n_stts is not divisible by n_procs, add 1 extra stt to the load of the last r proc
        if rank < nprocs - r:
            return np.arange(rank*m, (rank+1)*m, dtype='int')
        else:
            k = rank - (nprocs - r)
            return np.arange(rank*m + k, (rank+1)*m + k + 1, dtype='int') # the math checks out, I think
######################### MAIN #########################

NICO_DIR = Path('/gpfs/groups/gc098/yy1098')
RELAXED_STT_DIR = NICO_DIR / 'ML_RELAXATION_step2_scaled/MACE-OMAT'
CURRENT_DIR = NICO_DIR / 'DIMENSIONALITY_REDUCTION'
FEATURE_DIR = CURRENT_DIR / 'halides_materials_features'
TIMING_DIR = CURRENT_DIR / 'halides_time_stats'
nfeatures = 20
######################################################################
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()
######################################################################
job_id = os.environ['SLURM_ARRAY_TASK_ID']
job_dir = CURRENT_DIR / f'job_mats_lists/job-{job_id}'
######################################################################
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
######################################################################
with open(job_dir / 'mat_ids.txt') as fo:
    mat_ids = list(map(int, fo.readlines()))

with open(job_dir / 'nstts_job.txt') as fo:
    nstts_tot = int(fo.readline())
######################################################################
# Load  all structures into a list
print('Loading structures...')
all_stts = []
mat_n_stts = np.zeros(len(mat_ids), dtype='int')
for k, mat_id in tqdm(enumerate(mat_ids)):
    mat_file = RELAXED_STT_DIR / f'MACE-OMAT_{mat_id}-structures-relaxed.txt.gz'
    mat_stts = structure_opener(
        filename=str(mat_file),
        oxidation_dict=oxidation_dict,
        compressed=True)
    all_stts.extend(mat_stts)
    mat_n_stts[k] = len(mat_stts)
######################################################################
# Partition structures over MPI procs
nstts_tot = len(all_stts)
ii_job = distribute_stts(nstts_tot, nprocs, rank)
stts_job = [all_stts[i] for i in ii_job]
del all_stts
######################################################################
# Featurize structures
print(f'[{rank}] Featurizing {len(stts_job)} structures...')
results_job = np.zeros((len(stts_job), nfeatures+1))
for k , stt in tqdm(enumerate(stts_job)):
    fv, vt = featurize_structure(stt)
    results_job[k,:nfeatures] = fv
    results_job[k,nfeatures] = vt
######################################################################
# Gather results from all ranks to rank 0
print(f'[{rank}] Done!')

sendcounts = comm.gather(results_job.size, root=0)

if rank == 0:
    recvbuf = np.empty((nstts_tot, nfeatures + 1), dtype=results_job.dtype)

    # displacements in ELEMENTS
    displs = np.zeros(len(sendcounts), dtype=np.int64)
    displs[1:] = np.cumsum(sendcounts[:-1])
else:
    recvbuf = None
    displs = None

if rank == 0:
    comm.Gatherv(
        sendbuf=results_job.ravel(),
        recvbuf=(recvbuf.ravel(), (sendcounts, displs)),
        root=0
    )
else:
    comm.Gatherv(
        sendbuf=results_job.ravel(),
        recvbuf=None,
        root=0
    )
######################################################################
# Associate each vector/compute time to correct matls and save to disk
nstts_gathered = 0

if rank == 0:
    for imat, nstts in zip(mat_ids, mat_n_stts):
        new_nstts_gathered = nstts_gathered + nstts
        mat_results = recvbuf[nstts_gathered:nstts_gathered+nstts]
        feature_vectors = mat_results[:,:nfeatures]
        vectorization_times = mat_results[:,nfeatures]

        np.save(FEATURE_DIR / f'mat-{imat}_features.npy', feature_vectors)
        np.save(TIMING_DIR / f'mat-{imat}_time_stats.npy', vectorization_times)
