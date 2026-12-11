from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from seaborn import jointplot, histplot

LOGREG_DIR = Path('/Volumes/D-Rive3/Research/halides/Nico_logreg_model_performances_HeMo/')

def get_run_dir(feature_type, nfeatures, nfolds, stdized, parent_dir=LOGREG_DIR, sigma_threshold=1):
    if nfolds > 1:
        folds_label = f'{nfolds}folds'
    else:
        folds_label = 'full_dataset'

    if not stdized:
        folds_label += '_raw_features'

    return parent_dir / feature_type / f'sigma_threshold_{sigma_threshold}' / f'{nfeatures}_features' / folds_label

def get_scores(feature_type, nfeatures, nfolds, stdized):
    run_dir = get_run_dir(feature_type, nfeatures, nfolds, stdized)
    scores = np.load(run_dir / 'all_scores.npy')
    return scores


def plot_scores(feature_type, nfeatures, nfolds, stdized):
    run_dir = get_run_dir(feature_type, nfeatures, nfolds, stdized)
    scores = np.load(run_dir / 'all_scores.npy')

    if nfolds > 1:
        labels = ['training score', f'validation score ({nfolds}-CV)']
    else: 
        labels = ['training score', f'test core']

    df = pd.DataFrame({lbl:sc for lbl, sc in zip(labels, scores.T)})
    jointplot(data=df, x='training score', y=labels[1], kind='reg')
    plt.show()


features_dir = Path('~/Desktop/simulation_outputs/halides/DIMENSIONALITY_REDUCTION').expanduser()

feature_type = 'all_anions'
nfolds = 10
stdized = True
nfeatures = 6

# plot_scores(feature_type, nfeatures, nfolds, stdized)

scores = get_scores(feature_type, nfeatures, nfolds, stdized)

diffs = scores[:,1] - scores[:,0]

histplot(diffs, bins=100, kde=True)
plt.show()