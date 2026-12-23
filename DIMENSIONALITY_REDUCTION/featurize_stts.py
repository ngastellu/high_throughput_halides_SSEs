#!/usr/bin/env python3

"""Featurize the lowest-energy structure of each material (MPI) and write the descriptors and Li conductivities to a CSV; -1 marks materials without MD."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from mpi4py import MPI
from features import StructureFeatures
from universal_structure_opener import structure_opener
from logging_utils import get_logger
logger = get_logger(__file__)

"""This script featurizes the structures obtained from a HT pipeline (i.e. the lowest energy structure
obtained for each material), and writes the resulting feature vectors and Li conductivities (if computed)
to a CSV. The Li conductivities of structures on which a MD calculation was not run (and therefore for
which a Li conductivity is not computed) are stored as -1."""


MAIN_DIR = Path('Test')
STTS_DIR = MAIN_DIR / 'Structures_ranked_ML'
relaxer_MLIP = 'MACE-OMAT'
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals

def load_structures(mat_ids):
    stts = []
    for mat_id in tqdm(mat_ids):
        stts.append(structure_opener(filename= STTS_DIR / f'{relaxer_MLIP}_{mat_id}-structure-relaxed.txt.gz',oxidation_dict=oxidation_dict)[0])
    return stts

def get_stt_ids(mat_ids, resume_dat):
    return np.array([resume_dat[str(imat)]['min_stt_id'] for imat in mat_ids])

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

def featurize_structures(stts, all_anions):
    return np.array([StructureFeatures(stt, all_anions=all_anions).feature_vector() for stt in tqdm(stts)])

def get_sigmas(csv_path):
    df = pd.read_csv(csv_path)
    df = df.loc[:, ['Material', 'sigma_300K_M3GNet']]
    material_ids = df['Material'].to_numpy().astype('int')
    sigmas = df['sigma_300K_M3GNet'].to_numpy().astype('float')
    return material_ids, sigmas

#-------------------------------------------- MAIN ---------------------------------------------
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()
root = 0
current_dir = MAIN_DIR / 'DIMENSIONALITY_REDUCTION'
dat_resume = json.load(open(MAIN_DIR / 'Materials-summary_step6.json'))['mat_id']
sigma_csv_path = current_dir / 'Previous_results_M3GNet_sigmas.csv'
use_full_anion_sublattice = True

# Distribute matls over different MPI processes
nb_mats = 10100
all_mat_ids = range(nb_mats)
mat_ids = distribute_stts(nb_mats, nprocs, rank)
logger.info(f'[{rank}] Loading {len(mat_ids)} structures')
stts = load_structures(mat_ids)
stt_ids = get_stt_ids(mat_ids, dat_resume)
logger.info(f'[{rank}] Featurizing structures')
feature_vectors = featurize_structures(stts, use_full_anion_sublattice)
logger.info(f'[{rank}] Gathering results')
out_arr = np.hstack((mat_ids[:,None], stt_ids[:,None], feature_vectors))
ncols = out_arr.shape[1]
sendcounts = comm.gather(out_arr.size, root=root)

if rank == 0:
    recvbuf = np.empty((nb_mats, ncols), dtype=out_arr.dtype)
    # displacements in ELEMENTS
    displs = np.zeros(len(sendcounts), dtype=np.int64)
    displs[1:] = np.cumsum(sendcounts[:-1])
else:
    recvbuf = None
    displs = None

if rank == 0:
    comm.Gatherv(
        sendbuf=out_arr.ravel(),
        recvbuf=(recvbuf.ravel(), (sendcounts, displs)),
        root=0
    )
else:
    comm.Gatherv(
        sendbuf=out_arr.ravel(),
        recvbuf=None,
        root=0
    )
# Associate each feature vector to correct matls
if rank == 0:
    if use_full_anion_sublattice:
        out_csv = current_dir / 'Structures_featurized_full_anion_sublattice.csv'
    else:
        out_csv = current_dir / 'Structures_featurized.csv'
    logger.info(f'Saving everything to {out_csv}...')
    mat_ids = recvbuf[:,0].astype('int')
    stt_ids = recvbuf[:,1].astype('int')
    feature_vecs = recvbuf[:,2:]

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
######################################################################
# Add Li conductivities to each material
    data_dict = {'Mat_ID': mat_ids, 'Stt ID': stt_ids}
    data_dict |= {col: f for col, f in zip(feature_names, feature_vecs.T)}
    df = pd.DataFrame(data_dict)
    candidate_ids, MD_sigmas = get_sigmas(sigma_csv_path)
    # Build a mapping from candidate_ids to sigmas_md
    sigma_map = pd.Series(MD_sigmas, index=candidate_ids)
    df['sigmas_300K_M3GNet'] = df['Mat_ID'].map(sigma_map).fillna(-1)
    df.to_csv(out_csv)




