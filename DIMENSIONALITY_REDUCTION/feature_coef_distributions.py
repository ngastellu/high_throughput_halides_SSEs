import json
from pathlib import Path
import joblib 
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


DATA_DIR = Path('~/Desktop/simulation_outputs/halides').expanduser()
LOGREG_DIR = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'Nico_logreg_model_performances_HeMo'

stt_csv = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'Nico_stts_featurized_all_anions_no_sigmas.csv'
comp_csv = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'compositions_fractions_all_mats.csv'


feature_types = ['structural','compositional','mixed']
folds_label = '176folds'

colors = sns.color_palette("husl", 3)
fig, ax = plt.subplots(3,1)#,figsize=(12, 6))

fig.subplots_adjust(left=0.065, 
                    bottom=0.097,
                    right=0.988, 
                    top=0.976,
                    wspace=0.2,
                    hspace=0.115)

for k, tup in enumerate(zip(feature_types, colors)):
    feature_type, clr = tup
    if feature_type == 'structural':
        nfeatures_best = 2
        df_stt = pd.read_csv(stt_csv)
        all_feature_names = list(df_stt.columns)[1:]
    elif feature_type == 'compositional':
        nfeatures_best = 5
        df_comp = pd.read_csv(comp_csv)
        all_feature_names = list(df_comp.columns)[1:]
        all_feature_names.remove('nI')
    else:
        nfeatures_best = 8
        df_stt = pd.read_csv(stt_csv)
        df_comp = pd.read_csv(comp_csv)
        feature_names_stt = list(df_stt.columns)[1:]
        feature_names_comp = list(df_comp.columns)[1:]
        all_feature_names = feature_names_stt + feature_names_comp
        all_feature_names.remove('nI')


    model_dir = LOGREG_DIR / feature_type / f'{nfeatures_best}_features' / folds_label
    best_model_info = json.load(open(model_dir / 'best_model_info.json'))
    best_features = best_model_info['features']
    feature_names = [all_feature_names[k] for k in best_features]

    models = joblib.load(model_dir / 'best_logreg_models.joblib')
    coefs = np.array([model['model'].coef_[0] for model in models])    
    df_coefs = pd.DataFrame({fn: c for fn, c in zip(feature_names, coefs.T)})


    # Violin distributions
    sns.violinplot(
        data=df_coefs,
        order=feature_names,
        color=clr,  
        inner=None,
        cut=0,
        ax=ax[k],
    )

    # Individual observations
    sns.stripplot(
        data=df_coefs,
        order=feature_names,
        color="black",
        size=5,
        alpha=0.7,
        jitter=0.01,
        ax=ax[k],
    )
    ax[k].set_ylabel(r"Fit coefficient")

ax[-1].set_xlabel('Features')

plt.show()