import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
from utils_feature_selection import parse_data 



def model_instability(models, X):
    """Estimates the model instability with respect to different train-validation splits.
    i.e. How much does the model's prediction change if we change the train-validation split?"""
    return np.mean(np.var([m.predict_proba(X) for m in models],axis=1))

def cv_test_score(models, X, y):
    """Computes the test score by averging the scores of models from CV on unseen data."""
    return np.mean([m.score(X,y) for m in models])


RANDOM_SEED = 64
TRAIN_SIZE = 0.8

# LOGREG_DIR = Path('/Volumes/D-Rive3/Research/halides/Nico_logreg_model_performances/')
DATA_DIR = Path('~/Desktop/simulation_outputs/halides').expanduser()
LOGREG_DIR = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'Nico_logreg_model_performances_HeMo'

stt_csv = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'Nico_stts_featurized_all_anions_no_sigmas.csv'
comp_csv = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'compositions_fractions_all_mats.csv'
sigmas_csv = DATA_DIR / 'ML_IONIC_CONDUCTIVITY_step8' / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv'

folds_label = 'LOOCV'
colors = sns.color_palette("husl", 3)

fig, axs = plt.subplots(2,3)

for j, tup in enumerate(zip(['structural', 'compositional', 'mixed'], colors)):
    feature_type, clr = tup 

    if feature_type == 'structural':
        X, y = parse_data(stt_csv, sigmas_csv, sigma_threshold=1)
        nfeatures_list = np.arange(1,21)
        stdized_lbl = ''
    elif feature_type == 'compositional':
        X, y = parse_data(comp_csv, sigmas_csv, sigma_threshold=1)
        nfeatures_list = np.arange(1,16)
        # stdized_lbl = '_raw_features'
        stdized_lbl = ''
    else:
        Xstt, y = parse_data(stt_csv, sigmas_csv, sigma_threshold=1)
        Xcomp, y = parse_data(comp_csv, sigmas_csv, sigma_threshold=1)
        X = np.concatenate((Xstt, Xcomp), axis=1)
        nfeatures_list = np.arange(2,8)
        stdized_lbl = ''

    Xtr, Xte, ytr, yte = train_test_split(X,y,train_size=TRAIN_SIZE,random_state=RANDOM_SEED)

    test_scores = np.zeros(len(nfeatures_list))
    test_scores_cv = np.zeros(len(nfeatures_list))
    instabilities = np.zeros(len(nfeatures_list))
    for k, n in enumerate(nfeatures_list):
        model_dir = LOGREG_DIR / feature_type / 'sigma_threshold_1' / f'{n}_features{stdized_lbl}' / folds_label
        models = joblib.load(model_dir / 'best_logreg_models.joblib')
        model_summary_data = json.load(open(model_dir / 'best_model_info.json'))
        best_features = model_summary_data['features']
        Xtr_s = Xtr[:, best_features]
        Xte_s = Xte[:, best_features]

        # train model on best feature subset and full training data
        new_model = LogisticRegression(random_state=RANDOM_SEED, max_iter=10000)
        new_model.fit(Xtr_s, ytr)
        test_scores[k] = new_model.score(Xte_s, yte)
        test_scores_cv[k] = cv_test_score(models, Xte_s, yte)
        instabilities[k] = model_instability(models, Xte_s)
    
    if feature_type != 'mixed':
        axs[0,j].set_xticks(nfeatures_list[1::2], labels=nfeatures_list[1::2].astype('str'))
    else:
        axs[0,j].set_xticks(nfeatures_list, labels=nfeatures_list.astype('str'))

    axs[1,j].sharex(axs[0,j])
    axs[0,j].plot(nfeatures_list, test_scores, 'o-', c=clr, alpha=0.7,  label=feature_type)
    axs[1,j].plot(nfeatures_list, instabilities, 'o-', c=clr, alpha=0.7,  label=feature_type)
    axs[1,j].set_xlabel('# of features')

axs[0,0].set_ylabel('Test score (of top feature combo from LOOCV)')
axs[1,0].set_ylabel('Model instability')

for ax in axs[1]:
    ax.sharey(axs[1,-1])

for ax in axs.T:
    ax[0].legend()
plt.show()