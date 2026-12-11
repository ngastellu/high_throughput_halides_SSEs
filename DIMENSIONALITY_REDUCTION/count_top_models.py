from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils_feature_selection import parse_data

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
        # X, y = parse_data(stt_csv, sigmas_csv, sigma_threshold=1)
        nfeatures_list = np.arange(1,21)
        stdized_lbl = ''
    elif feature_type == 'compositional':
        # X, y = parse_data(comp_csv, sigmas_csv, sigma_threshold=1)
        nfeatures_list = np.arange(1,16)
        # stdized_lbl = '_raw_features'
        stdized_lbl = ''
    else:
        # Xstt, y = parse_data(stt_csv, sigmas_csv, sigma_threshold=1)
        # Xcomp, y = parse_data(comp_csv, sigmas_csv, sigma_threshold=1)
        # X = np.concatenate((Xstt, Xcomp), axis=1)
        nfeatures_list = np.arange(2,9)
        stdized_lbl = ''

    # Xtr, Xte, ytr, yte = train_test_split(X,y,train_size=TRAIN_SIZE,random_state=RANDOM_SEED)

    n_top_models = np.zeros(len(nfeatures_list), dtype='int')
    top_scores = np.zeros(len(nfeatures_list))
    for k, n in enumerate(nfeatures_list):
        # model_dir = LOGREG_DIR / feature_type / 'sigma_threshold_1' / 'random_seed_64' / f'{n}_features{stdized_lbl}' / folds_label
        model_dir = LOGREG_DIR / feature_type / 'sigma_threshold_1' / f'{n}_features{stdized_lbl}' / folds_label
        val_scores = np.load(model_dir / 'all_scores.npy')[:,1]
        top_val_score = val_scores.max()
        # print(top_val_score)
        n_top_models[k] = (val_scores == top_val_score).sum()
        top_scores[k] = top_val_score
        print(top_val_score)

    if feature_type != 'mixed':
        axs[0,j].set_xticks(nfeatures_list[1::2], labels=nfeatures_list[1::2].astype('str'))
    else:
        axs[0,j].set_xticks(nfeatures_list, labels=nfeatures_list.astype('str'))

    axs[1,j].sharex(axs[0,j])
    axs[1,j].sharex(axs[0,j])
    axs[0,j].plot(nfeatures_list, n_top_models, 'o-', c=clr, alpha=0.7,  label=feature_type)
    axs[1,j].plot(nfeatures_list, top_scores, 'o-', c=clr, alpha=0.7,  label=feature_type)
    axs[1,j].set_xlabel('# of features')

axs[0,0].set_ylabel('# of top models')
axs[1,0].set_ylabel('Top classification LOOCV score')

for ax in axs[1]:
    ax.sharey(axs[1,-1])

for ax in axs.T:
    ax[0].legend()

plt.show()
