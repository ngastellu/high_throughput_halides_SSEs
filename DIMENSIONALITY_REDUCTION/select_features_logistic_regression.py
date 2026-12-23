#!/usr/bin/env python
"""MPI search of the best n-feature combinations for the logistic-regression classifier: 80/20 split, cross-validation on the training set. Environment: NFEATURES, STANDARDIZE, SUBLATTICE."""

import os
import json
from pathlib import Path
import numpy as np
from mpi4py import MPI
from utils_logistic_regression import (
    parse_data,
    prepare_training_data,
    test_n_feature_combinations,
    select_training_outputs_mpi,
    prepare_save_dict
)
from logging_utils import get_logger
logger = get_logger(__file__)
SAVE_DIR = Path('Test/DIMENSIONALITY_REDUCTION/Logreg_model_performances') / os.environ['SUBLATTICE']
Path.mkdir(SAVE_DIR, exist_ok=True, parents=True)

#################################### MAIN #######################################
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()
root = 0
logger.info(f'Hello from rank {rank} / {nprocs-1}!')
n = int(os.environ['NFEATURES']) # number of features in model
try:
    stdize_bool = int(os.environ['STANDARDIZE'])
    if stdize_bool == 0:
        standardize = False
    else:
        standardize = True
except (KeyError, ValueError):
    standardize = True
nfolds = 40 # for cross-validation
sigma_threshold = 5e-2
if rank == 0:
    logger.info('%s', '*' * 10)
    logger.info(f'{n = }\n')
    logger.info(f'{standardize = }\n')
    logger.info(f'{nfolds = }\n')
    logger.info(f'{sigma_threshold = }\n')
    logger.info('%s', '*' * 10)
current_dir = Path('Test/DIMENSIONALITY_REDUCTION')
# The features were computed on the full anion sublattice (see featurize_stts.py, use_full_anion_sublattice = True)
csv_path = current_dir / 'Structures_featurized_sigmas_full_anion_sublattice.csv'
if rank == 0:
    logger.info('Reading data from:  %s', csv_path)
X, y = parse_data(csv_path, sigma_threshold)
# 80 % / 20 % split (seed = 0); the (optionally standardized) 80 % training set is used for the cross-validated feature selection.
# All ranks build the same split (same seed), so ii_tr only needs to be saved once, by the root rank.
X_tr, y_tr, ii_tr = prepare_training_data(X, y, standardize=standardize, return_ii=True, seed=0)
nfeatures = X_tr.shape[1]
if rank == root:
    np.save(SAVE_DIR / f'ii_tr-{n}.npy', ii_tr)
best_score_feature_combo, best_out, lowest_iter_feature_combo, fastest_out = test_n_feature_combinations(n, X_tr, y_tr, nprocs, rank, nfeatures, nfolds)
logger.info(f'{best_score_feature_combo = }')
logger.info(f'{lowest_iter_feature_combo = }')
if nprocs > 1: # MPI
    selected_best = select_training_outputs_mpi(best_out, best_score_feature_combo, comm, mode='score', root=root)
    selected_fastest = select_training_outputs_mpi(fastest_out, lowest_iter_feature_combo, comm, mode='iters', root=root)
    if rank == 0:
        best_score_feature_combo, *best_out = selected_best
        lowest_iter_feature_combo, *fastest_out = selected_fastest
if rank == 0:
    best_coefs = best_out[2]
    fastest_coefs = fastest_out[2]
    if standardize:
        work_dir = SAVE_DIR / f'{n}_features' / f'standardized_{nfolds}folds'
    else:
        work_dir = SAVE_DIR / f'{n}_features' / f'raw_features_{nfolds}folds'
    logger.info('Saving everything to:  %s', work_dir)
    Path.mkdir(work_dir, exist_ok=True, parents=True)
    np.save(work_dir / 'best_coefs.npy', best_coefs)
    np.save(work_dir / 'fastest_coefs.npy', fastest_coefs)
    save_dict = prepare_save_dict(best_score_feature_combo, best_out, lowest_iter_feature_combo, fastest_out, sigma_threshold)
    json_out = work_dir / 'summary.json'
    json.dump(save_dict, json_out.open('w'))




