#!/usr/bin/env python

import os
import json
from pathlib import Path
import numpy as np
from mpi4py import MPI
from utils_logistic_regression import ( 
    parse_data, 
    test_n_feature_combinations,
    select_training_outputs_mpi, 
    prepare_save_dict
)


SAVE_DIR = Path('Nico_logreg_model_performances_HeMo') / os.environ['SUBLATTICE']
Path.mkdir(SAVE_DIR, exist_ok=True, parents=True)


def check_same_training_data(ii_tr,rank,nprocs,root,n):
    """Each process sends its training data to root, which then checks if all process' training
    data is identical. If it is not, it raises an error."""
    nsamples = ii_tr.shape[0]
    if rank == root:
        recvbuf = np.empty((nprocs,nsamples))
    else:
        recvbuf = None
    
    comm.Gatherv(sendbuf=ii_tr, recvbuf=recvbuf, root=root)

    if rank == 0:
        all_same = np.all(np.all(recvbuf == recvbuf[0,:], axis=0))
        if not all_same:
            print(f'!!! Training data differs between ranks !!!')
            np.save(SAVE_DIR / f'ii_tr_all_ranks-{n}.npy', recvbuf)
        else:
            np.save(SAVE_DIR / f'ii_tr-{n}.npy', ii_tr)

#################################### MAIN ########################################
# 
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()
root = 0

print(f'Hello from rank {rank} / {nprocs-1}!', flush=True)
############################################################################
n = int(os.environ['NFEATURES']) # number of features in model
try:
    stdize_bool = int(os.environ['STANDARDIZE'])
    if stdize_bool == 0:
        standardize = False
    else:
        standardize = True
except:
    standardize = True
nfolds = 40 # for cross-validation
sigma_threshold = 5e-1
if rank == 0:
    print('*' * 10)
    print(f'{n = }\n')
    print(f'{standardize = }\n')
    print(f'{nfolds = }\n')
    print(f'{sigma_threshold = }\n')
    print('*' * 10)
############################################################################
current_dir = Path('~/scratch/DIMENSIONALITY_REDUCTION').expanduser()

stt_features_csv_path = current_dir / f'Nico_stts_featurized_{os.environ["SUBLATTICE"]}_no_sigmas.csv'
sigmas_csv_path = current_dir / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv'

if rank == 0:
    print('Reading features from: ', stt_features_csv_path)
    print('Reading sigmas from: ', sigmas_csv_path)

X, y = parse_data(stt_features_csv_path, sigmas_csv_path, sigma_threshold)
nfeatures = X.shape[1]

best_score_feature_combo, best_out, lowest_iter_feature_combo, fastest_out = test_n_feature_combinations(n, X, y, nprocs, rank, nfeatures, nfolds)

print(f'{best_score_feature_combo = }')
print(f'{lowest_iter_feature_combo = }')
############################################################################
if nprocs > 1: # MPI
    selected_best = select_training_outputs_mpi(best_out, best_score_feature_combo, comm, mode='score', root=root)
    selected_fastest = select_training_outputs_mpi(fastest_out, lowest_iter_feature_combo, comm, mode='iters', root=root)

    if rank == 0:
        best_score_feature_combo, *best_out = selected_best
        lowest_iter_feature_combo, *fastest_out = selected_fastest
############################################################################
if rank == 0:
    best_coefs = best_out[2]
    fastest_coefs = fastest_out[2]
    
    if nfolds > 1:
        folds_label = f'{nfolds}folds'
    else:
        folds_label = 'full_dataset'
    
    if standardize:
        work_dir = SAVE_DIR / f'{n}_features' / f'standardized_{folds_label}'
    else:
        work_dir = SAVE_DIR / f'{n}_features' / f'raw_{folds_label}'
    
    print('Saving everything to: ', work_dir)

    Path.mkdir(work_dir, exist_ok=True, parents=True)

    np.save(work_dir / 'best_coefs.npy', best_coefs)
    np.save(work_dir / 'fastest_coefs.npy', fastest_coefs)

    save_dict = prepare_save_dict(best_score_feature_combo, best_out, lowest_iter_feature_combo, fastest_out, sigma_threshold)
    json_out = work_dir / 'summary.json'
    json.dump(save_dict, json_out.open('w'))