
import json
from pathlib import Path
import joblib 
import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import seaborn as sns
from bokeh import palettes
import matplotlib.pyplot as plt
from utils_feature_selection import parse_data
from qcnico.plt_utils import setup_tex


RANDOM_SEED = 64

DATA_DIR = Path('~/Desktop/simulation_outputs/halides').expanduser()
LOGREG_DIR = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'Nico_logreg_model_performances_HeMo'

stt_csv = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'Nico_stts_featurized_all_anions_no_sigmas.csv'
comp_csv = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'compositions_fractions_all_mats.csv'
sigmas_csv = DATA_DIR / 'ML_IONIC_CONDUCTIVITY_step8' / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv'


refit = True
feature_types = ['structural','compositional','mixed']
folds_label = '176folds'


scaler = StandardScaler()

colors = sns.color_palette("husl", 3)
misclassification_color = palettes.bokeh['Bokeh'][3][0] # cool-looking red

setup_tex()
fig, axs = plt.subplots(3,1,sharex=False)
fig.subplots_adjust(left=0.081, 
                    bottom=0.054,
                    right=0.978, 
                    top=0.976,
                    wspace=0.083,
                    hspace=0.071)

for feature_type, ax in zip(feature_types, axs):

    if feature_type == 'structural':
        X, y = parse_data(stt_csv, sigmas_csv, sigma_threshold=1)
        nfeatures_best = 2
        clr = colors[0]
    elif feature_type == 'compositional':
        X, y = parse_data(comp_csv, sigmas_csv, sigma_threshold=1)
        nfeatures_best = 5
        clr = colors[1]
    else:
        nfeatures_best = 8
        Xstt, y = parse_data(stt_csv, sigmas_csv, sigma_threshold=1)
        Xcomp, y = parse_data(comp_csv, sigmas_csv, sigma_threshold=1)
        X = np.concatenate((Xstt, Xcomp), axis=1)
        clr = colors[2]


    model_dir = LOGREG_DIR / feature_type / f'{nfeatures_best}_features' / folds_label
    best_model_info = json.load(open(model_dir / 'best_model_info.json'))
    best_features = best_model_info['features']

    X_s = X[:,best_features]
    X_s = scaler.fit_transform(X_s)
    x = np.concatenate((X_s, np.ones((X_s.shape[0],1))),axis=1)

    # refit model on full data set
    if refit:
        model = LogisticRegression(max_iter=10000, random_state=RANDOM_SEED)
        model.fit(X_s, y)
        p = model.predict_proba(X_s)[:,1]
        coefs = np.hstack((model.coef_[0], model.intercept_))
        x = x @ coefs
        score = model.score(X_s, y)
        correct_class =  (y == model.predict(X_s))
    else:
        models = joblib.load(model_dir / 'best_logreg_models.joblib')
        coefs = np.array([m['model'].coef_[0] for m in models])
        intercepts = np.array([m['model'].intercept_ for m in models])
        coefs = np.concatenate((coefs, intercepts), axis=1)
        x = np.mean([x @ c for c in coefs],axis=0) 
        p = np.mean([m.predict_proba(X_s) for m in models], axis=0)[:,1]
        score = np.mean([m.score(X_s, y) for m in models], axis=0)
        correct_class = (p >= 0.5) == y

    if feature_type == 'structural':
        print(x.min(),x.max())
        plot_x = np.linspace(-3, 3, 1000)
        plot_curve = sigmoid(plot_x)
    else:
        plot_x = np.linspace(-12, 12, 1000)
        plot_curve = sigmoid(plot_x)

    print(f'{score = }')


    ax.plot(plot_x, plot_curve, c=clr, label=feature_type)
    ax.plot(x[correct_class],p[correct_class],'o',alpha=0.6,c=clr)

    ax.plot(x[~correct_class], p[~correct_class],'x', alpha=0.9,c=misclassification_color,label='misclassified',ms=10,linewidth=5)
    ax.axvline(x=0,ymin=0,ymax=1,c='k',lw=0.6,ls='--')
    ax.legend()
    ax.set_xticks([])
    ax.set_ylabel('$P(\hat{\sigma} \ge 1\,$mS/cm$)$')

    ax.text(
        0.95, 0.05,
        f'accuracy = {score*100:.1f}\\%',
        transform=ax.transAxes,
        ha='right',
        va='bottom'
    )

axs[-1].set_xlabel('$\sum_{i}\\theta_i x_i$',fontsize=21)


plt.show()