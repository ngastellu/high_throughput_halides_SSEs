
#!/usr/bin/env python

import os
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from mpi4py import MPI
from utils_feature_selection import ( 
    parse_data, 
    test_n_feature_combinations,
    test_n_feature_combinations_cv,
    test_n_feature_combinations_mixed,
    test_n_feature_combinations_mixed_cv,
    select_training_outputs_mpi, 
    prepare_save_dict
)
from mpi_utils import gather_arrays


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
RANDOM_SEED = 64
model_type = os.environ['MODEL_TYPE']
features_type = os.environ['FEATURE_TYPE']
n = int(os.environ['NFEATURES']) # number of features in model
nfolds = int(os.environ['NFOLDS']) # for cross-validation
save_all_scores = True
sigma_threshold = float(os.environ['SIGMA_THRESHOLD']) # mS/cm
if nfolds == 1:
    train_size = 0.9
elif nfolds == -1: # do LOOCV on full train/test set
    train_size = 1.0
############################################################################
if model_type == 'logistic_regression':
    model = LogisticRegression(random_state=RANDOM_SEED, max_iter=10000, penalty=None)
    task = 'classification'
    model_lbl = 'logreg'
elif model_type == 'gaussian_process_regression':
    kernel = ConstantKernel() * RBF(length_scale=np.ones(n)) + WhiteKernel(noise_level=1.0)
    model = GaussianProcessRegressor(kernel=kernel, random_state=RANDOM_SEED, normalize_y=True)
    task = 'regression'
    model_lbl = 'gpr'
elif model_type == 'linear_regression':
    model = LinearRegression()
    task = 'regression'
    model_lbl = 'linreg'
elif model_type == 'ridge_regression':
    l2_reg = 1.0
    tol=0.0001
    max_iter = 100000
    model = Ridge(alpha=l2_reg, tol=tol, max_iter=max_iter, random_state=RANDOM_SEED)
    task='regression'
    model_lbl = 'ridge'
else:
    raise ValueError(f"!!! MODEL_TYPE = {model_type} not recognized !!!")
if task == 'regression':
    sigma_threshold = None
############################################################################    
SAVE_DIR = Path(f'Nico_{model_lbl}_model_performances_HeMo')
SAVE_DIR /= features_type
if sigma_threshold is not None:
    SAVE_DIR /= f'sigma_threshold_{sigma_threshold}/random_seed_{RANDOM_SEED}/no_l2_penalty'
Path.mkdir(SAVE_DIR, exist_ok=True, parents=True)
############################################################################
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()
root = 0

print(f'Hello from rank {rank} / {nprocs-1}!', flush=True)
############################################################################
current_dir = Path('~/scratch/DIMENSIONALITY_REDUCTION').expanduser()

if features_type in ['all_anions', 'most_electronegative']:
    features_csv_path = current_dir / f'Nico_stts_featurized_{features_type}_no_sigmas.csv'
    standardize_x = True
    pipeline = Pipeline(steps=[("scaler", StandardScaler()), ("model", model)])
elif features_type == 'compositions':
    features_csv_path = current_dir / f'compositions_fractions_all_mats.csv'
    standardize_x = True
    pipeline = Pipeline(steps=[("scaler", StandardScaler()), ("model", model)])
elif features_type == 'all':
    stt_features_csv_path = current_dir / f'Nico_stts_featurized_all_anions_no_sigmas.csv'
    comp_features_csv_path = current_dir / f'compositions_fractions_all_mats.csv'
    pipeline = Pipeline(steps=[("scaler", StandardScaler()), ("model", model)])
    standardize_x = True
else:
    raise ValueError(f'Unexpected value of FEATURES_TYPE: {features_type}')

sigmas_csv_path = current_dir / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv'
############################################################################
if task == 'regression':
    log_y = True
else:
    log_y = False
############################################################################
############################################################################
# Test different feature combinations here
if features_type != 'all':
    X, y = parse_data(features_csv_path, sigmas_csv_path, sigma_threshold, log_y=log_y)
    nsamples, nfeatures = X.shape
    if nfolds == -1:
        nfolds = nsamples # leave-one-out cross-validation


    if rank == 0:
        print('*' * 10)
        print(f'{n = }')
        print(f'{model_type = }')
        print(f'{nfolds = }')
        print(f'{sigma_threshold = }')
        print('Reading features from: ', features_csv_path)
        print('Reading sigmas from: ', sigmas_csv_path)
        print('*' * 10)
 
    if nfolds != 1:
        features_test_out = test_n_feature_combinations_cv(n, X, y, pipeline, RANDOM_SEED, nfolds, nprocs, rank, nfeatures, return_all_scores=save_all_scores,train_size=train_size)
    else:
        features_test_out = test_n_feature_combinations(n, X, y, pipeline, RANDOM_SEED, train_size, nprocs, rank, nfeatures, return_all_scores=save_all_scores)

    if save_all_scores:
        best_score_feature_combo, best_out, all_scores_local = features_test_out
        if nprocs > 1:
            all_scores_global = gather_arrays(all_scores_local, comm, no_mix=False, root=root)
        else:
            all_scores_global = all_scores_local
    else:
        best_score_feature_combo, best_out = features_test_out
else:
    X_stt, y1 = parse_data(stt_features_csv_path, sigmas_csv_path, sigma_threshold, log_y=log_y)
    X_comp, y2 = parse_data(comp_features_csv_path, sigmas_csv_path, sigma_threshold, log_y=log_y)
    assert np.all(y1==y2)
    X = np.concatenate((X_stt, X_comp), axis=1)
    y = y1
    nfeatures_stt = X_stt.shape[1]
    nfeatures_comp = X_comp.shape[1]
    nsamples, nfeatures = X.shape
    if nfolds == -1:
        nfolds = nsamples # leave-one-out cross-validation
 
    if rank == 0:
        print('*' * 10)
        print(f'{n = }')
        print(f'{model_type = }')
        print(f'{nfolds = }')
        print(f'{sigma_threshold = }')
        print('Reading structural features from: ', stt_features_csv_path)
        print('Reading compositional features from: ', comp_features_csv_path)
        print('Reading sigmas from: ', sigmas_csv_path)
        print('*' * 10)
    
        
    if nfolds != 1:
        features_test_out = test_n_feature_combinations_mixed_cv(n, X, y, pipeline, RANDOM_SEED, nfolds, nprocs, rank, nfeatures_stt, nfeatures_comp, return_all_scores=save_all_scores,train_size=train_size)
    else:
        features_test_out = test_n_feature_combinations_mixed(n, X, y, pipeline, RANDOM_SEED, train_size, nprocs, rank, nfeatures_stt, nfeatures_comp, return_all_scores=save_all_scores)

    if save_all_scores:
        best_score_feature_combo, best_out, all_scores_local = features_test_out
        if nprocs > 1:
            all_scores_global = gather_arrays(all_scores_local, comm, no_mix=False, root=root)
        else:
            all_scores_global = all_scores_local
    else:
        best_score_feature_combo, best_out = features_test_out

print(f'{best_score_feature_combo = }')
############################################################################
if nprocs > 1: # MPI
    selected_best = select_training_outputs_mpi(best_out, best_score_feature_combo, comm, root=root)

    if rank == 0:
        best_score_feature_combo, *best_out = selected_best
############################################################################
if rank == 0:    
    if nfolds != 1:
        folds_label = f'{nfolds}folds'
        val_or_test = 'validation'
    else:
        folds_label = 'full_dataset_1shot'
        val_or_test = 'test'

    if not standardize_x:
        folds_label += '_raw_features'
        
    work_dir = SAVE_DIR / f'{n}_features' / folds_label

    print('Saving everything to: ', work_dir)

    Path.mkdir(work_dir, exist_ok=True, parents=True)

    save_dict = prepare_save_dict(best_score_feature_combo, best_out, sigma_threshold, val_or_test)
    json_out = work_dir / 'best_model_info.json'
    json.dump(save_dict, json_out.open('w'))

    # Save actual model
    best_model = best_out[-1]
    if nfolds != 1:
        joblib.dump(best_model, work_dir / f'best_{model_lbl}_models.joblib')
    else:
        joblib.dump(best_model, work_dir / f'best_{model_lbl}_model.joblib')

    if save_all_scores:
        np.save(work_dir / 'all_scores.npy', all_scores_global)
