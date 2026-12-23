"""Helper functions of the feature-selection scripts: data parsing, train/test split, cross-validated scoring of feature combinations."""

from itertools import combinations
import numpy as np
from numpy.random import default_rng
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from tqdm import tqdm
from mpi_utils import distribute_inds, gather_arrays
from logging_utils import get_logger
logger = get_logger(__file__)

def test_features(feature_inds, X, y, nfolds=40):
    X = X[:,feature_inds]
    lr = LogisticRegression(random_state=0, max_iter=5000)
    if nfolds > 1:
        cv_out = cross_validate(lr, X, y, cv=nfolds, return_estimator=True, return_train_score=True)
        val_scores = cv_out['test_score']
        tr_scores = cv_out['train_score']
        lr_models = cv_out['estimator']
        coefs = np.array([lr.coef_ for lr in lr_models])
        n_iters = np.array([lr.n_iter_ for lr in lr_models]).reshape(nfolds)
        return val_scores, n_iters, coefs, tr_scores
    else:
        lr.fit(X,y)
        train_score = lr.score(X,y)
        return train_score, lr.n_iter_, lr.coef_

def test_n_feature_combinations(n, X, y, nprocs=1, rank=0, nb_features_all=20, nfolds=40):
    best_score = 0
    lowest_iter = np.inf
    all_feature_subsets = np.array(list(combinations(range(nb_features_all), n)))
    n_combos = len(all_feature_subsets)
    if nprocs > 1: # MPI case: divide feature combos between different procs
        logger.info(f'[{rank}] Now considering combinations of {n} features ({n_combos} distinct combinations)')
        ifeature_subsets = distribute_inds(n_combos, nprocs, rank)
        feature_subsets = all_feature_subsets[ifeature_subsets]
    else:
        feature_subsets = all_feature_subsets

    for fs in tqdm(feature_subsets):
        test_out = test_features(fs, X, y, nfolds)

        if nfolds > 1:
            score = np.mean(test_out[0])
            n_iters = np.mean(test_out[1])
        else:
            score = test_out[0]
            n_iters = test_out[1]

        if score > best_score:
            best_score = score
            best_score_feature_combination = fs
            best_out = test_out
        if n_iters < lowest_iter:
            lowest_iter = n_iters
            lowest_iter_feature_combination = fs
            fastest_out = test_out

    return best_score_feature_combination, best_out, lowest_iter_feature_combination, fastest_out

def parse_data(csv_path, sigma_threshold):
    df = pd.read_csv(csv_path)
    df = df[df['sigmas_300K_M3GNet'] > 0]
    X = df.iloc[:,4:-1].to_numpy()
    y = (df.iloc[:,-1] > sigma_threshold).to_numpy()
    return X, y

def prepare_training_data(X, y, standardize=False, return_ii=False, seed=0):
    if standardize:
        mu = np.mean(X,axis=0)
        sigma = np.std(X,axis=0)
        logger.info(f'Standardizing data:\n{mu = }\n{sigma = }')
        X = (X-mu)/sigma
    rng = default_rng(seed)
    dataset_size = X.shape[0]
    shuffled_training_indices = rng.permutation(np.arange(dataset_size))
    tr_fraction = 0.8 # fraction of data to be used in training set
    i_tr_max = int(dataset_size*tr_fraction)
    ii_tr = shuffled_training_indices[:i_tr_max]
    X_tr = X[ii_tr,:]
    y_tr = y[ii_tr]

    if return_ii:
        return X_tr, y_tr, ii_tr
    else:
        return X_tr, y_tr

def select_training_outputs_mpi(train_out, feature_combo, comm, mode, root=0):
    """Gathers training outputs from different MPI processes and prepares them for saving.
    
    If `mode` = 'score', then the elements of the training outputs corresponding to the 
    highest classification score are retained.
    
    If `mode` = 'iters', then the elements of the training outputs corresponding to the
    lowest number of iterations are retained."""
    valid_modes = ['score', 'iters']
    if mode not in valid_modes:
        raise ValueError(f"Invalid value for mode argument: {mode}. Must be one of: {valid_modes}")

    cross_validated = len(train_out) == 4
    scores = train_out[0]
    iters = train_out[1]
    coefs = train_out[2]
    all_scores = gather_arrays(scores, comm, no_mix=True, root=root)
    all_iters = gather_arrays(iters, comm, no_mix=True, root=root)
    all_coefs = gather_arrays(coefs, comm, no_mix=True, root=root)
    all_feature_combos = gather_arrays(feature_combo, comm, no_mix=True, root=root) # add extra dim to feature combo to avoid mixing them upon gather
    rank = comm.Get_rank()
    if rank == 0:
        logger.info(f'{feature_combo = }')
        logger.info(f'{all_feature_combos = }')

    if cross_validated:
        tr_scores = train_out[3]
        all_tr_scores = gather_arrays(tr_scores, comm, no_mix=True, root=root)

    rank = comm.Get_rank()
    if rank == 0:
        if cross_validated:
            if mode == 'score':
                iselect = np.argmax(np.mean(all_scores, axis=1))
            else:
                iselect = np.argmin(np.mean(all_iters, axis=1))
            return all_feature_combos[iselect], all_scores[iselect], all_iters[iselect], all_coefs[iselect], all_tr_scores[iselect]
        else:
            if mode == 'score':
                iselect = np.argmax(all_scores)
            else:
                iselect = np.argmin(all_iters)
            return all_feature_combos[iselect], all_scores[iselect], all_iters[iselect], all_coefs[iselect]
    else:
        return None

def np2pyint(arr):
    return [int(x) for x in arr]

def prepare_save_dict(best_feature_combo, best_out, fastest_feature_combo, fastest_out, sigma_threshold):
    cross_validated = len(best_out) == 4
    logger.info('%s', len(best_out))
    out_dict = {}
    out_dict['sigma_threshold'] = sigma_threshold
    out_dict['best_score'] = {'features': np2pyint(best_feature_combo),
                              'n_iters': np2pyint(best_out[1])}
    out_dict['lowest_n_iter'] = {'features': np2pyint(fastest_feature_combo),
                              'n_iters': np2pyint(fastest_out[1])}
    if cross_validated:
        out_dict['best_score']['val_score'] = list(best_out[0])
        out_dict['best_score']['train_score'] = list(best_out[3])
        out_dict['lowest_n_iter']['val_score'] = list(fastest_out[0])
        out_dict['lowest_n_iter']['train_score'] = list(fastest_out[3])
    else:
        out_dict['best_score']['train_score'] = best_out[0]
        out_dict['lowest_n_iter']['train_score'] = fastest_out[0]

    return out_dict




