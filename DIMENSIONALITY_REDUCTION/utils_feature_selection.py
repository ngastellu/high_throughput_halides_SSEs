from itertools import combinations
from math import comb
import numpy as np
from numpy.random import default_rng
import pandas as pd
from sklearn.model_selection import cross_validate, train_test_split, KFold
from tqdm import tqdm
from mpi_utils import distribute_inds, gather_arrays



# Columns of the `all_scores` arrays returned by the `test_n_feature_combinations*` functions
ALL_SCORES_COLUMNS = ['train_accuracy', 'val_accuracy', 'train_log_loss', 'val_log_loss']
LOG_LOSS_EPS = 1e-15 # probabilities are clipped to [eps, 1-eps] so that confidently wrong predictions give a finite log loss


def per_sample_log_loss(model, X, y, eps=LOG_LOSS_EPS):
    """Log loss of each sample in (X, y) under a fitted binary classifier."""
    p = np.clip(model.predict_proba(X)[:, 1], eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def test_features_cv(model, feature_inds, X, y, cv):
    """Returns the fold-averaged training and validation accuracies, the fitted models, the fold-averaged training log loss, and the
    validation log loss pooled over all held-out samples (i.e. each sample is scored by the model of the fold in which it was held out)."""
    X = X[:,feature_inds]
    cv_out = cross_validate(model, X, y, cv=cv, return_estimator=True, return_train_score=True)
    val_scores = cv_out['test_score']
    tr_scores = cv_out['train_score']
    models = cv_out['estimator']

    # `cv` is seeded, so `cv.split` reproduces the splits used by `cross_validate`
    tr_log_losses = np.zeros(len(models))
    val_log_losses = np.zeros(X.shape[0])
    for k, (m, (ii_tr, ii_val)) in enumerate(zip(models, cv.split(X, y))):
        tr_log_losses[k] = np.mean(per_sample_log_loss(m, X[ii_tr], y[ii_tr]))
        val_log_losses[ii_val] = per_sample_log_loss(m, X[ii_val], y[ii_val])

    return np.mean(tr_scores), np.mean(val_scores), models, np.mean(tr_log_losses), np.mean(val_log_losses)

def test_features(model, feature_inds, Xtr, ytr, Xte, yte):
    Xtr = Xtr[:, feature_inds]
    Xte = Xte[:, feature_inds]
    model.fit(Xtr, ytr)
    train_score = model.score(Xtr, ytr)
    test_score = model.score(Xte, yte)
    train_log_loss = np.mean(per_sample_log_loss(model, Xtr, ytr))
    test_log_loss = np.mean(per_sample_log_loss(model, Xte, yte))
    return train_score, test_score, model, train_log_loss, test_log_loss
    

def test_n_feature_combinations_cv(n, X, y, model, random_seed, nfolds, nprocs=1, rank=0, nb_features_all=20, return_all_scores=False, train_size=0.8):
    best_score = -np.inf
    all_feature_subsets = np.array(list(combinations(range(nb_features_all), n)))
    n_combos = len(all_feature_subsets)

    if train_size == 1:
        Xtr = X
        ytr = y
    else:
        Xtr, _, ytr, _ = train_test_split(X,y,random_state=random_seed,train_size=train_size,stratify=y)

    if nfolds < 0:
        nfolds = Xtr.shape[0]
    cv = KFold(n_splits=nfolds, shuffle=True, random_state=random_seed)

    if nprocs > 1: # MPI case: divide feature combos between different procs
        print(f'[{rank}] Now considering combinations of {n} features ({n_combos} distinct combinations)')
        ifeature_subsets = distribute_inds(n_combos, nprocs, rank)
        feature_subsets = all_feature_subsets[ifeature_subsets]
    else:
        feature_subsets = all_feature_subsets

    if return_all_scores:
        all_scores = np.zeros((len(feature_subsets),len(ALL_SCORES_COLUMNS)))

    if rank == nprocs-1:
        iterator = tqdm(enumerate(feature_subsets), total=len(feature_subsets))
    else:
        iterator = enumerate(feature_subsets)

    for k, fs in iterator:
        train_score, val_score, fitted_models, train_log_loss, val_log_loss = test_features_cv(model, fs, Xtr, ytr, cv)

        if val_score > best_score:
            best_score = val_score
            best_score_feature_combination = fs
            best_out = (train_score, val_score, fitted_models)

        if return_all_scores:
            all_scores[k,0] = np.mean(train_score)
            all_scores[k,1] = val_score # validation averaged over folds
            all_scores[k,2] = train_log_loss # averaged over folds
            all_scores[k,3] = val_log_loss # averaged over all held-out samples

    # output of combinations is deterministic, so no need to save the feature combos associated with each score
    if return_all_scores:
        return best_score_feature_combination, best_out, all_scores 
    else:
        return best_score_feature_combination, best_out


def test_n_feature_combinations(n, X, y, model, random_seed, train_size, nprocs=1, rank=0, nb_features_all=20, return_all_scores=False):
    best_score = -np.inf
    all_feature_subsets = np.array(list(combinations(range(nb_features_all), n)))
    n_combos = len(all_feature_subsets)

    Xtr, Xte, ytr, yte = train_test_split(X,y,random_state=random_seed,train_size=train_size,stratify=y)

    if nprocs > 1: # MPI case: divide feature combos between different procs
        print(f'[{rank}] Now considering combinations of {n} features ({n_combos} distinct combinations)')
        ifeature_subsets = distribute_inds(n_combos, nprocs, rank)
        feature_subsets = all_feature_subsets[ifeature_subsets]
    else:
        feature_subsets = all_feature_subsets

    if return_all_scores:
        all_scores = np.zeros((len(feature_subsets),len(ALL_SCORES_COLUMNS)))

    if rank == nprocs-1:
        iterator = tqdm(enumerate(feature_subsets), total=len(feature_subsets))
    else:
        iterator = enumerate(feature_subsets)

    for k, fs in iterator:
        train_score, test_score, fitted_model, train_log_loss, test_log_loss = test_features(model, fs, Xtr, ytr, Xte, yte)

        if test_score > best_score:
            best_score = test_score
            best_score_feature_combination = fs
            best_out = (train_score, test_score, fitted_model)

        if return_all_scores:
            all_scores[k,0] = train_score
            all_scores[k,1] = test_score
            all_scores[k,2] = train_log_loss
            all_scores[k,3] = test_log_loss

    # output of combinations is deterministic, so no need to save the feature combos associated with each score
    if return_all_scores:
        return best_score_feature_combination, best_out, all_scores 
    else:
        return best_score_feature_combination, best_out



def select_training_outputs_mpi(features_test_out, feature_combos, comm, root=0):
    """Gathers training outputs from different MPI processes and prepares them for saving."""

    tr_score = features_test_out[0]
    ranking_score = features_test_out[1]
    
    try:
        score_iter = iter(ranking_score)
        score_is_iter = True
    except TypeError:
        score_is_iter = False

    if score_is_iter:
        ranking_score = np.mean(ranking_score)
        tr_score = np.mean(tr_score)

        
    all_ranking_scores = np.array(comm.gather(ranking_score, root=root))
    all_tr_scores = np.array(comm.gather(tr_score, root=root))

    all_feature_combos = gather_arrays(feature_combos, comm, no_mix=True, root=root) # add extra dim to feature combo to avoid mixing them upon gather

    models = features_test_out[2]
    all_models = comm.gather(models, root=root)

    rank = comm.Get_rank()
    if rank == 0:
        # print(f'{feature_combo = }')
        # print(f'{all_feature_combos = }')
        print(f'{all_ranking_scores.shape = }')
        print(f'{all_feature_combos.shape = }')

    if rank == 0:
        iselect = np.argmax(all_ranking_scores)
        return all_feature_combos[iselect], all_tr_scores[iselect], all_ranking_scores[iselect], all_models[iselect]
    else:
        return None


def test_n_feature_combinations_mixed(n, X, y, model, random_seed, train_size, nprocs=1, rank=0, nb_features_stt=20, nb_features_comp=16, return_all_scores=False):
    """Tests MIXED combinations of features"""
    n_combos = count_mixed_feature_combinations(n, nb_features_stt, nb_features_comp) 
    
    Xtr, Xte, ytr, yte = train_test_split(X,y,random_state=random_seed,train_size=train_size,stratify=y)

    start = rank * n_combos // nprocs
    stop = (rank + 1) * n_combos // nprocs
    print(f'Rank {rank}: {start = } ---> {stop = }')

    n_combos = stop - start # local to rank

    if return_all_scores:
        all_scores = np.empty((n_combos, len(ALL_SCORES_COLUMNS)))

 
    best_score = -np.inf
    if rank == nprocs - 1:
        iterator = tqdm(enumerate(range(start, stop)), total=n_combos)
    else:
        iterator = enumerate(range(start, stop))
    for j, k in iterator:
        feature_subset = mixed_combination_from_index(nb_features_stt, nb_features_comp, n, k)
        train_score, test_score, fitted_model, train_log_loss, test_log_loss = test_features(model, feature_subset, Xtr, ytr, Xte, yte)
        
        if test_score > best_score:
            best_score = test_score
            best_score_feature_combination = feature_subset
            best_out = (train_score, test_score, fitted_model)

        if return_all_scores:
            all_scores[j,0] = train_score
            all_scores[j,1] = test_score
            all_scores[j,2] = train_log_loss
            all_scores[j,3] = test_log_loss

    # output of combinations is deterministic, so no need to save the feature combos associated with each score
    if return_all_scores:
        return np.array(best_score_feature_combination), best_out, all_scores
    else:
        return np.array(best_score_feature_combination), best_out

def test_n_feature_combinations_mixed_cv(n, X, y, model, random_seed, nfolds, nprocs=1, rank=0, nb_features_stt=20, nb_features_comp=16, return_all_scores=False, train_size=0.8):
    """Tests MIXED combinations of features"""
    n_combos = count_mixed_feature_combinations(n, nb_features_stt, nb_features_comp) 
    
    if train_size == 1:
        Xtr = X
        ytr = y
    else:
        Xtr, _, ytr, _ = train_test_split(X,y,random_state=random_seed,train_size=train_size,stratify=y)

    if nfolds < 0:
        nfolds = Xtr.shape[0]
    cv = KFold(n_splits=nfolds, shuffle=True, random_state=random_seed)

    start = rank * n_combos // nprocs
    stop = (rank + 1) * n_combos // nprocs
    print(f'Rank {rank}: {start = } ---> {stop = }')

    n_combos = stop - start # local to rank

    if return_all_scores:
        all_scores = np.empty((n_combos, len(ALL_SCORES_COLUMNS)))

 
    best_score = -np.inf
    if rank == nprocs - 1:
        iterator = tqdm(enumerate(range(start, stop)), total=n_combos)
    else:
        iterator = enumerate(range(start, stop))
    for j, k in iterator:
        feature_subset = mixed_combination_from_index(nb_features_stt, nb_features_comp, n, k)
        train_score, val_score, fitted_model, train_log_loss, val_log_loss = test_features_cv(model, feature_subset, Xtr, ytr, cv)
        
        if val_score > best_score:
            best_score = val_score
            best_score_feature_combination = feature_subset
            best_out = (train_score, val_score, fitted_model)

        if return_all_scores:
            all_scores[j,0] = train_score
            all_scores[j,1] = val_score
            all_scores[j,2] = train_log_loss # averaged over folds
            all_scores[j,3] = val_log_loss # averaged over all held-out samples

    # output of combinations is deterministic, so no need to save the feature combos associated with each score
    if return_all_scores:
        return np.array(best_score_feature_combination), best_out, all_scores
    else:
        return np.array(best_score_feature_combination), best_out


def parse_data(features_csv_path, sigmas_csv_path, sigma_threshold, standardize_x=False, standardize_y=False, log_y=False):
    df_features = pd.read_csv(features_csv_path)
    df_sigmas = pd.read_csv(sigmas_csv_path)
    df = df_features.merge(df_sigmas, on='mat_id', how='right')

    if 'nI' in df.columns and np.all(df['nI'].to_numpy() == 0):
        df.drop(columns=['nI'], inplace=True)


    X = df.iloc[:,1:-1].to_numpy()
    if standardize_x:
        mu = np.mean(X,axis=0)
        sigma = np.std(X,axis=0)
        print(f'Standardizing features:\n{mu = }\n{sigma = }')
        X = (X-mu)/sigma

    if sigma_threshold is not None:
        y = (df['sigma_Li[mS/cm]'] > sigma_threshold).to_numpy()
    else:
        y = df['sigma_Li[mS/cm]'].to_numpy()
        if log_y:
            y = np.log10(y)
        if standardize_y:
            mu = np.mean(y)
            sigma = np.std(y)
            print(f'Standardizing conductivities:\n{mu = }\n{sigma = }')
            y = (y-mu)/sigma

    return X, y

def prepare_training_data(X, y, return_ii=False, seed=0):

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


def np2pyint(arr):
    return [int(x) for x in arr]


def prepare_save_dict(best_feature_combo, best_out, sigma_threshold, val_or_test):
    out_dict = {}

    if sigma_threshold is not None:
        out_dict['sigma_threshold'] = sigma_threshold

    out_dict['features'] = np2pyint(best_feature_combo)
    out_dict['train_score'] = best_out[0]
    out_dict[f'{val_or_test}_score'] = best_out[1]
    
    return out_dict


def combination_from_index(n, r, k):
    """
    Return the k-th lexicographic combination of range(n) taken r at a time. This allows us to access the k-th combo directly
    without looping over all previous combos (as would be the case with itertools.combinations).
    """
    result = []
    start = 0

    for remaining in range(r, 0, -1):
        for x in range(start, n):
            count = comb(n - x - 1, remaining - 1)

            if k < count:
                result.append(x)
                start = x + 1
                break

            k -= count

    return tuple(result)

def mixed_combination_from_index(n_structural,n_compositional,r,k):
    """
    Return the k-th mixed combination of r features.

    Structural features are indexed:
        0, ..., n_structural - 1

    Compositional features are indexed:
        n_structural, ..., n_structural + n_compositional - 1

    Only combinations containing at least one feature from
    each group are included.

    0 <= k < total number of mixed combinations.
    """

    # Find which structural/compositional split contains k.
    for n_structural_selected in range(1, r):
        n_compositional_selected = r - n_structural_selected
        if n_structural_selected > n_structural or n_compositional_selected > n_compositional:
            continue

        n_structural_combos = comb(n_structural, n_structural_selected)
        n_compositional_combos = comb(n_compositional, n_compositional_selected)

        block_size = n_structural_combos * n_compositional_combos

        if k < block_size:
            # k is inside this structural/compositional split.

            structural_index = k // n_compositional_combos
            compositional_index = k % n_compositional_combos

            structural = combination_from_index(n_structural, n_structural_selected, structural_index)
            compositional = combination_from_index(n_compositional, n_compositional_selected, compositional_index)

            # Shift compositional indices into the full feature space.
            compositional = tuple(i + n_structural for i in compositional)

            return structural + compositional

        k -= block_size

    raise IndexError("Combination index out of range")

def count_mixed_feature_combinations(n, nb_features_stt, nb_features_comp):
    nb_features_all = nb_features_comp + nb_features_stt
    return comb(nb_features_all, n) - comb(nb_features_stt, n) - comb(nb_features_comp, n)
