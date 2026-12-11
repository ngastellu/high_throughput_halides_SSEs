#!/usr/bin/env python

import os
from pathlib import Path
from itertools import combinations 
from pathlib import Path
import numpy as np
from numpy.random import default_rng
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from tqdm import tqdm
from mpi4py import MPI


SAVE_DIR = Path(f'{os.environ["STTS_FROM"]}_logreg_model_performances') / os.environ['SUBLATTICE']
Path.mkdir(SAVE_DIR, exist_ok=True, parents=True)

############################################################################
def distribute_inds(N, nprocs, rank):
    """Determines indices of structures that will be relaxed by process nb. `rank`. Tries to
    balance computational load evenly between all processes."""
    m = N // nprocs
    r = N % nprocs

    if r == 0:
        return np.arange(rank*m, (rank+1)*m, dtype='int')
    else: # If N is not divisible by n_procs, add 1 extra stt to the load of the last r proc
        if rank < nprocs - r:
            return np.arange(rank*m, (rank+1)*m, dtype='int')
        else:
            k = rank - (nprocs - r)
            return np.arange(rank*m + k, (rank+1)*m + k + 1, dtype='int') # the math checks out, I think
############################################################################
def test_features(feature_inds, X, y, num_folds=40):
    X = X[:,feature_inds]
    lr = LogisticRegression(random_state=0, max_iter=5000)
    if num_folds > 1:
        return cross_val_score(lr, X, y, cv=num_folds)
    else:
        lr.fit(X,y)
        return lr.score(X,y)
############################################################################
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
# MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()
root = 0

print(f'Hello from rank {rank} / {nprocs-1}!', flush=True)
############################################################################
n = int(os.environ['NFEATURES']) # number of features in model
standardize = False
############################################################################
current_dir = Path('/gpfs/groups/gc098/yy1098/DIMENSIONALITY_REDUCTION')
csv_path = current_dir / 'Yasmine_feature_vectors_sigmas.csv'

print(f'[{rank}] Reading data from: {csv_path}')
df = pd.read_csv(csv_path)

sigma_threshold = 5e-2
print(f'[{rank}] Superionicity threshold = {sigma_threshold}')
df = df[df['sigmas_300K_M3GNet'] > 0]

X = df.iloc[:,4:-1].to_numpy()
y = (df.iloc[:,-1] > sigma_threshold).to_numpy()
############################################################################
if standardize:
    mu = np.mean(X,axis=0)
    sigma = np.std(X,axis=0)
    print(f'[{rank}] Standardizing data:\n{mu = }\n{sigma = }')
    X = (X-mu)/sigma

rng = default_rng(0)
dataset_size = X.shape[0]
shuffled_training_indices = rng.permutation(np.arange(dataset_size))

tr_fraction = 0.8 # fraction of data to be used in training set
i_tr_max = int(dataset_size*tr_fraction)
ii_tr = shuffled_training_indices[:i_tr_max]

check_same_training_data(ii_tr,rank,nprocs,root,n)

X_tr = X[ii_tr,:]
y_tr = y[ii_tr]

nb_features_all = X.shape[1]
############################################################################
best_score = 0
all_feature_subsets = np.array(list(combinations(range(nb_features_all), n)))
n_combos = len(all_feature_subsets)
print(f'[{rank}] Now considering combinations of {n} features ({n_combos} distinct combinations)')
ifeature_subsets = distribute_inds(n_combos, nprocs, rank)
feature_subsets = all_feature_subsets[ifeature_subsets]

for fs in tqdm(feature_subsets):
    cv_scores = test_features(fs, X_tr, y_tr)
    avg_score = np.mean(cv_scores)
    if avg_score > best_score:
        best_score = avg_score
        best_feature_combination = fs
############################################################################
print(f'[{rank}] Done! Gathering results.')
out_arr = np.hstack(([best_score],best_feature_combination))

if rank == root:
    recvbuf = np.empty([nprocs, out_arr.size])
else:
    recvbuf = None

comm.Gatherv(sendbuf=out_arr, recvbuf=recvbuf, root=0)

if rank == 0:
    best_score_index = np.argmax(recvbuf[:,0])
    best_score = recvbuf[best_score_index,0]
    best_feature_combo = recvbuf[best_score_index,1:]

    print(f'{best_score = }')
    print(f'{best_feature_combo = }')

    if standardize:
        score_npy = f'best_score-{n}features_stdized.npy'
        features_npy = f'best_features-{n}features_stdized.npy'
    else:
        score_npy = f'best_score-{n}features.npy'
        features_npy = f'best_features-{n}features.npy'
     
    print(f'[{rank}] saving best score to:', score_npy)
    np.save(SAVE_DIR / score_npy, best_score)
    
    print(f'[{rank}] Saving best feature combination to:', features_npy)
    np.save(SAVE_DIR / features_npy, best_feature_combo)