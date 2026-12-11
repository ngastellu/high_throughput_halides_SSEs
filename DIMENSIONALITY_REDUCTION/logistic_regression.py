#!/usr/bin/env python3

import json
from itertools import combinations 
from pathlib import Path
import numpy as np
from numpy.random import default_rng
import pandas as pd
from scipy.special import binom
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from tqdm import tqdm


def test_features(feature_inds, X, y, num_folds=40):
    X = X[:,feature_inds]
    lr = LogisticRegression(random_state=0, max_iter=10000)
    if num_folds > 1:
        return cross_val_score(lr, X, y, cv=num_folds)
    else:
        lr.fit(X,y)
        return lr.score(X,y)




# data_dir = Path('c:/Users/YY1098/Data/halides/')
# csv_path = data_dir / 'Yasmine_feature_vectors_sigmas.csv'

current_dir = Path('/gpfs/groups/gc098/yy1098/DIMENSIONALITY_REDUCTION')
csv_path = current_dir / 'Yasmine_feature_vectors_sigmas.csv'

df = pd.read_csv(csv_path)

sigma_threshold = 5e-2
df = df[df['sigmas_300K_M3GNet'] > 0]

X = df.iloc[:,4:-1].to_numpy()
y = (df.iloc[:,-1] > sigma_threshold).to_numpy()

standardize = False

if standardize:
    mu = np.mean(X,axis=0)
    sigma = np.std(X,axis=0)
    X = (X-mu)/sigma

rng = default_rng(0)
rng.shuffle(X, axis=0)

tr_fraction = 0.8 # fraction of data to be used in training set
i_tr_max = int(X.shape[0]*tr_fraction)

X_tr = X[:i_tr_max,:]
y_tr = y[:i_tr_max]

X_te = X[i_tr_max:,:]
y_te = y[i_tr_max:]

nb_features = X.shape[1]

results_dict = {}

#for n in range(1,nb_features+1):
for n in range(10,11):
    best_score = 0
    feature_subsets = combinations(range(nb_features), n)
    n_combos = binom(nb_features, n)
    print(f'Now considering combinations of {n} features ({n_combos} distinct combinations)')
    for fs in tqdm(feature_subsets, total=n_combos):
        cv_scores = test_features(fs, X_tr, y_tr)
        avg_score = np.mean(cv_scores)
        if avg_score > best_score:
            best_score = avg_score
            best_feature_combination = fs
    results_dict[f'{n} features'] = {'best CV score': best_score, 'feature indices': best_feature_combination}
    print(f'Done! {best_score = }')

with open('LR_CV_test_Yasmine_stts.json', 'w') as fo:
    json.dump(results_dict, fo)
