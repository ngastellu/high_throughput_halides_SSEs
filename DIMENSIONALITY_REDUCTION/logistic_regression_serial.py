"""Serial exhaustive search of the best feature combinations for a logistic-regression classifier of superionic conductors (NFEATURES and SUBLATTICE from the environment)."""

import os
from itertools import combinations
from pathlib import Path
import numpy as np
from numpy.random import default_rng
from scipy.special import binom
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from tqdm import tqdm
from logging_utils import get_logger
logger = get_logger(__file__)

def test_features(feature_inds, X, y, num_folds=40):
    X = X[:,feature_inds]
    lr = LogisticRegression(random_state=0, max_iter=5000)
    if num_folds > 1:
        return cross_val_score(lr, X, y, cv=num_folds)
    else:
        lr.fit(X,y)
        return lr.score(X,y)

#################################### MAIN ########################################
SAVE_DIR = Path('Test/DIMENSIONALITY_REDUCTION/Logreg_model_performances') / os.environ['SUBLATTICE']
Path.mkdir(SAVE_DIR, exist_ok=True, parents=True)
n = int(os.environ['NFEATURES']) # number of features in model
standardize = False
current_dir = Path('Test/DIMENSIONALITY_REDUCTION')
csv_path = current_dir / 'Structures_featurized_sigmas_full_anion_sublattice.csv'
logger.info(f'Reading data from: {csv_path}')
df = pd.read_csv(csv_path)
sigma_threshold = 5e-2
logger.info(f'Superionicity threshold = {sigma_threshold}')
df = df[df['sigmas_300K_M3GNet'] > 0]
X = df.iloc[:,4:-1].to_numpy()
y = (df.iloc[:,-1] > sigma_threshold).to_numpy()

if standardize:
    mu = np.mean(X,axis=0)
    sigma = np.std(X,axis=0)
    logger.info(f'Standardizing data:\n{mu = }\n{sigma = }')
    X = (X-mu)/sigma

rng = default_rng(0)
dataset_size = X.shape[0]
shuffled_training_indices = rng.permutation(np.arange(dataset_size))
tr_fraction = 0.8 # fraction of data to be used in training set
i_tr_max = int(dataset_size*tr_fraction)
ii_tr = shuffled_training_indices[:i_tr_max]
np.save(SAVE_DIR / f'ii_tr-{n}.npy', ii_tr)
X_tr = X[ii_tr,:]
y_tr = y[ii_tr]
nb_features_all = X.shape[1]
best_score = 0
feature_subsets = combinations(range(nb_features_all), n)
n_combos = int(binom(nb_features_all, n))
logger.info(f'Now considering combinations of {n} features ({n_combos} distinct combinations)')

for fs in tqdm(feature_subsets, total=n_combos):
    cv_scores = test_features(fs, X_tr, y_tr)
    avg_score = np.mean(cv_scores)
    if avg_score > best_score:
        best_score = avg_score
        best_feature_combo = fs

logger.info(f'{best_score = }')
logger.info(f'{best_feature_combo = }')

if standardize:
    score_npy = f'best_score-{n}features_stdized.npy'
    features_npy = f'best_features-{n}features_stdized.npy'
else:
    score_npy = f'best_score-{n}features.npy'
    features_npy = f'best_features-{n}features.npy'

logger.info('saving best score to: %s', score_npy)
np.save(SAVE_DIR / score_npy, best_score)
logger.info('Saving best feature combination to: %s', features_npy)
np.save(SAVE_DIR / features_npy, best_feature_combo)




