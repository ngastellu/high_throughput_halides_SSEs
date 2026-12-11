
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

def test_features(feature_inds, X, y, num_folds=40):
    X = X[:,feature_inds]
    lr = LogisticRegression(random_state=0, max_iter=5000)
    if num_folds > 1:
        return cross_val_score(lr, X, y, cv=num_folds)
    else:
        lr.fit(X,y)
        return lr.score(X,y)
#################################### MAIN ########################################
SAVE_DIR = Path(f'{os.environ["STTS_FROM"]}_logreg_model_performances') / os.environ['SUBLATTICE']
Path.mkdir(SAVE_DIR, exist_ok=True, parents=True)
n = int(os.environ['NFEATURES']) # number of features in model
standardize = False
############################################################################

current_dir = Path('/gpfs/groups/gc098/yy1098/DIMENSIONALITY_REDUCTION')
csv_path = current_dir / 'Yasmine_feature_vectors_sigmas.csv'

print(f'Reading data from: {csv_path}')
df = pd.read_csv(csv_path)

sigma_threshold = 5e-2
print(f'Superionicity threshold = {sigma_threshold}')
df = df[df['sigmas_300K_M3GNet'] > 0]

X = df.iloc[:,4:-1].to_numpy()
y = (df.iloc[:,-1] > sigma_threshold).to_numpy()

if standardize:
    mu = np.mean(X,axis=0)
    sigma = np.std(X,axis=0)
    print(f'Standardizing data:\n{mu = }\n{sigma = }')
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
############################################################################
best_score = 0
feature_subsets = combinations(range(nb_features_all), n)
n_combos = int(binom(nb_features_all, n))
print(f'Now considering combinations of {n} features ({n_combos} distinct combinations)')
for fs in tqdm(feature_subsets, total=n_combos):
    cv_scores = test_features(fs, X_tr, y_tr)
    avg_score = np.mean(cv_scores)
    if avg_score > best_score:
        best_score = avg_score
        best_feature_combo = fs
############################################################################

print(f'{best_score = }')
print(f'{best_feature_combo = }')

if standardize:
    score_npy = f'best_score-{n}features_stdized.npy'
    features_npy = f'best_features-{n}features_stdized.npy'
else:
    score_npy = f'best_score-{n}features.npy'
    features_npy = f'best_features-{n}features.npy'

print('saving best score to:', score_npy)
np.save(SAVE_DIR / score_npy, best_score)

print('Saving best feature combination to:', features_npy)
np.save(SAVE_DIR / features_npy, best_feature_combo)