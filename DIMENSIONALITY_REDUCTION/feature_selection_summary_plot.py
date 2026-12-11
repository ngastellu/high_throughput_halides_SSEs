
import sys
import json
from pathlib import Path
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils_feature_selection import parse_data

def model_instability(models, X):
    """Estimates the model instability with respect to different train-validation splits.
    i.e. How much does the model's prediction change if we change the train-validation split?"""
    return np.mean(np.var([m.predict_proba(X) for m in models],axis=1))

RANDOM_SEED = 64
TRAIN_SIZE = 0.8
SIGMA_THRESHOLD = 1

# LOGREG_DIR = Path('/Volumes/D-Rive3/Research/halides/Nico_logreg_model_performances_HeMo/')
DATA_DIR = Path('~/Desktop/simulation_outputs/halides').expanduser()
LOGREG_DIR = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'Nico_logreg_model_performances_HeMo'

stt_csv = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'Nico_stts_featurized_all_anions_no_sigmas.csv'
comp_csv = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'compositions_fractions_all_mats.csv'
sigmas_csv = DATA_DIR / 'ML_IONIC_CONDUCTIVITY_step8' / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv'

folds_label = '176folds'

ALL_FEATURE_TYPES = ['structural', 'compositional', 'mixed']
FEATURE_TYPE_COLORS = dict(zip(ALL_FEATURE_TYPES, sns.color_palette("husl", 3)))
FEATURE_TYPE_PARAMS = {
    'structural': dict(nfeatures_list=np.arange(1,21), stdized_lbl='', n_top_models_yticks=[1,200,400,600,800]),
    'compositional': dict(nfeatures_list=np.arange(1,16), stdized_lbl='', n_top_models_yticks=[1,5,10,15,20,25]),
    'mixed': dict(nfeatures_list=np.arange(2,9), stdized_lbl='', n_top_models_yticks=[1,25,50,75,100,125]),
}


def load_features(feature_type):
    if feature_type == 'structural':
        return parse_data(stt_csv, sigmas_csv, sigma_threshold=SIGMA_THRESHOLD)
    elif feature_type == 'compositional':
        return parse_data(comp_csv, sigmas_csv, sigma_threshold=SIGMA_THRESHOLD)
    else:
        Xstt, y = parse_data(stt_csv, sigmas_csv, sigma_threshold=SIGMA_THRESHOLD)
        Xcomp, _ = parse_data(comp_csv, sigmas_csv, sigma_threshold=SIGMA_THRESHOLD)
        return np.concatenate((Xstt, Xcomp), axis=1), y


def feature_selection_summary_plot(feature_types=ALL_FEATURE_TYPES):
    """Plots the feature selection summary (# of top feature sets, LOOCV score, model
    instability vs. # of features) for one, two, or all three feature types."""

    plt.rcParams.update({
        "font.size": 14,
    })
    fig, axs = plt.subplots(3, len(feature_types), sharex='col', squeeze=False)
    fig.subplots_adjust(left=0.076,
                        bottom=0.079,
                        right=0.976,
                        top=0.976,
                        wspace=0.164,
                        hspace=0.071)

    # for ipython introspection
    ye = {}
    for j, feature_type in enumerate(feature_types):
        clr = FEATURE_TYPE_COLORS[feature_type]
        params = FEATURE_TYPE_PARAMS[feature_type]
        nfeatures_list = params['nfeatures_list']
        stdized_lbl = params['stdized_lbl']

        X, y = load_features(feature_type)

        top_scores = np.zeros(len(nfeatures_list))
        instabilities = np.zeros(len(nfeatures_list))
        n_top_models = np.zeros_like(nfeatures_list)
        for k, n in enumerate(nfeatures_list):
            model_dir = LOGREG_DIR / feature_type  / f'sigma_threshold_{SIGMA_THRESHOLD}' / f'{n}_features{stdized_lbl}' / folds_label
            models = joblib.load(model_dir / 'best_logreg_models.joblib')
            model_summary_data = json.load(open(model_dir / 'best_model_info.json'))

            val_scores = np.load(model_dir / 'all_scores.npy')[:,1]
            top_val_score = val_scores.max()
            top_scores[k] = top_val_score
            n_top_models[k] = (val_scores == top_val_score).sum()

            best_features = model_summary_data['features']
            X_s = X[:, best_features]

            # train model on best feature subset and full training data
            instabilities[k] = model_instability(models, X_s)

        ye[feature_type] = {'nfeatures_list': nfeatures_list,
                            'top_scores': top_scores,
                            'instabilities': instabilities}

        if feature_type != 'mixed':
            axs[0,j].set_xticks(nfeatures_list[1::2], labels=['']*len(nfeatures_list[1::2]))
            axs[1,j].set_xticks(nfeatures_list[1::2], labels=['']*len(nfeatures_list[1::2]))
            axs[2,j].set_xticks(nfeatures_list[1::2], labels=nfeatures_list[1::2].astype('str'))
        else:
            axs[0,j].set_xticks(nfeatures_list, labels=['']*len(nfeatures_list))
            axs[1,j].set_xticks(nfeatures_list, labels=['']*len(nfeatures_list))
            axs[2,j].set_xticks(nfeatures_list, labels=nfeatures_list.astype('str'))

        axs[0,j].plot(nfeatures_list, n_top_models, 'o-', c=clr, alpha=0.7,  label=feature_type)
        axs[1,j].plot(nfeatures_list, top_scores, 'o-', c=clr, alpha=0.7,  label=feature_type)
        axs[2,j].plot(nfeatures_list, instabilities, 'o-', c=clr, alpha=0.7,  label=feature_type)

        axs[-1,j].set_xlabel('# of features')
        # axs[0,j].set_yticks(params['n_top_models_yticks'])

        ii = np.lexsort((-1*instabilities, top_scores))
        print(f'{feature_type} --> {nfeatures_list[ii[-1]]} features ; top score =  {top_scores[ii[-1]]} ; {n_top_models[ii[-1]]} top scorers')

    axs[0,0].set_ylabel('# of top feature sets')
    axs[1,0].set_ylabel('LOOCV score')
    axs[2,0].set_ylabel('Model instability')

    for ax in axs[1]:
        ax.set_ylim([0.6,1])

    for ax in axs.T:
        ax[2].legend()

    return fig, axs, ye


if __name__ == '__main__':
    if len(sys.argv) > 1:
        feature_types = sys.argv[1:]
        try:
            fig, axs, ye = feature_selection_summary_plot(feature_types)
        except Exception as e:
            print('ERROR: ', e)
            print('Plotting results for all feature types...')
            fig, axs, ye = feature_selection_summary_plot()
    else:
        fig, axs, ye = feature_selection_summary_plot()

    plt.show()