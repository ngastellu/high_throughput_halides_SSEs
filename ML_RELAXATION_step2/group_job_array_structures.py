# Author: Nico Gastellu
# April 5, 2026


from pathlib import Path
from datetime import datetime
import numpy as np
from mpi4py import MPI
from universal_structure_opener import structure_opener, structure_saver

"""This script gathers all of the subsets of structures (produced by different job array)
corresponding to a single material, and saves into an individual structure file (i.e.,
similarly to the structures of materials whose relaxation was done in a single job.

We also handle the cases of possible crashed job arrays, where the resubmitted
job arrays which successfully ran contain fewer jobs than the crashed job arrays,
for which only a subset of jobs produced only a subset of the relaxed structure files.
A tell-tale symptom of such cases is when the stt file produced by job n+1 is older 
than the stt file produced by n."""

CURRENT_DIR = Path('/gpfs/groups/gc098/yy1098/ML_RELAXATION_step2_scaled')
STTS_DIR = CURRENT_DIR / 'MACE-OMAT'
COPY_DIR = STTS_DIR / 'job_array_outputs'
REDUNDANT_DIR = COPY_DIR / 'possibly_redundant'

oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals

def distribute_mats(n_mats, nprocs, rank):
    """Determines indices of structures that will be relaxed by process nb. `rank`. Tries to
    balance computational load evenly between all processes."""
    m = n_mats // nprocs
    r = n_mats % nprocs

    if r == 0:
        return np.arange(rank*m, (rank+1)*m, dtype='int')
    else: # If n_stts is not divisible by n_procs, add 1 extra stt to the load of the last r proc
        if rank < nprocs - r:
            return np.arange(rank*m, (rank+1)*m, dtype='int')
        else:
            k = rank - (nprocs - r)
            return np.arange(rank*m + k, (rank+1)*m + k + 1, dtype='int') # the math checks out, I think

def combine_structure_gzs(mat_id, nstts_mat):
    stt_files = STTS_DIR.glob(f'MACE-OMAT_{mat_id}-structures-relaxed-*.txt.gz')
    job_ids = sorted(int(txt.name.split('-')[-1].split('.')[0]) for txt in stt_files)
    
    stts_counter = 0
    mat_stts = []
    first_skipped_time = 0

    for ijob in job_ids:
        stt_file = STTS_DIR / f'MACE-OMAT_{mat_id}-structures-relaxed-{ijob}.txt.gz'
        if stts_counter < nstts_mat:
            last_saved_time = stt_file.stat().st_mtime
            job_stts = structure_opener(
                filename=str(stt_file),
                oxidation_dict=oxidation_dict,
                compressed=True)
            stts_counter += len(job_stts)
            mat_stts.extend(job_stts)
            stt_file.rename(COPY_DIR / stt_file.name)
        else:
            if first_skipped_time == 0: # only true at first pass
                first_skipped_time = stt_file.stat().st_mtime
            stt_file.rename(REDUNDANT_DIR / stt_file.name)
        
    structure_saver(filename=str(STTS_DIR / f'MACE-OMAT_{mat_id}-structures-relaxed.txt'), 
            all_stts=mat_stts,
            compressed=True)
    
    return last_saved_time, first_skipped_time
    
        
##########################################################################################
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()
##########################################################################################

Path.mkdir(REDUNDANT_DIR, parents=True, exist_ok=True)

mat_nstts_sorted = np.load(CURRENT_DIR / 'mat_nstts_sorted.npy')

# hashtable to check nb of structures for a given matl
mat_stts_dict = {imat:nstts for imat, nstts in mat_nstts_sorted}

# list of ids of matls which were relaxed using job_arrays
all_job_array_mat_ids = np.array(list({int(txt.name.split('_')[1].split('-')[0]) for txt in STTS_DIR.glob('*-relaxed-*.txt.gz')}))
nmats = all_job_array_mat_ids.shape[0]
ii_proc = distribute_mats(nmats, nprocs, rank)
job_array_mat_ids = all_job_array_mat_ids[ii_proc]
nmats_proc = job_array_mat_ids.shape[0]

headers = ['Mat ID', 'Last save time', 'First skip time']
with open(f'weird_times-{rank}.txt', 'w') as fo:
    fo.write(f'{headers[0]:<6}  {headers[1]:^20}  {headers[2]:>20}\n')
    for k, mat_id in enumerate(job_array_mat_ids):
        nstts = mat_stts_dict[mat_id]
        last_saved_time, first_skipped_time = combine_structure_gzs(mat_id, nstts)
        if last_saved_time < first_skipped_time:
            print(f'{mat_id}: {first_skipped_time - last_saved_time}')
            last_saved_date = datetime.fromtimestamp(last_saved_date)
            first_skipped_date = datetime.fromtimestamp(first_skipped_date)
            str_save = last_saved_date.strftime('%d %b %Y %H:%M:%S')
            str_skip = first_skipped_date.strftime('%d %b %Y %H:%M:%S')
            fo.write(f'{mat_id: 5d}  {str_save:^20} {str_skip:>20}\n')
        print(f'[{rank}] --> {k+1} / {nmats_proc}')