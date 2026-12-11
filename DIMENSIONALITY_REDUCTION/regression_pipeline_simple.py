#!/usr/bin/env python

import os
import sys
import joblib

import numpy as np
import pandas as pd
from pathlib import Path


from sklearn.model_selection import (
    KFold,
    GridSearchCV
)

# from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import (
    mean_squared_error,
    r2_score
)

# -----------------------------------------------------
# Load data
# -----------------------------------------------------


WORKDIR = Path('~/scratch/DIMENSIONALITY_REDUCTION').expanduser()
T = 300
NCPUS = int(os.environ['SLURM_CPUS_PER_TASK'])
print(f'Running on {NCPUS = }', flush=True)
SIGMAS_TYPE = 'HeMo'

MODEL_SAVE_DIR = WORKDIR / f'best_regression_estimators_{SIGMAS_TYPE}_sigmas'
if not MODEL_SAVE_DIR.exists():
    Path.mkdir(MODEL_SAVE_DIR)



def load_composition_data(fractional_compositions=True, sigmas_type=SIGMAS_TYPE):
    X = np.load(WORKDIR / 'compositions_vector.npy')

    if sigmas_type == 'HeMo':
        df = pd.read_csv(WORKDIR / f'sigma_Li_{T}K_calc_M3GNet_HeMo_max_intervals.csv')
    else:
        df = pd.read_csv(WORKDIR / f'sigma_Li_{T}K_calc_M3GNet.csv', index_col=0)

    ii = df['mat_id'].to_numpy() #- 1
    sigmas = df['sigma_Li[mS/cm]'].to_numpy()

    X = X[ii]


    if fractional_compositions:
        X = X.astype('float') / X.sum(axis=1)[:,None]

    column_names = ['nLi',
                    'nF', 'nCl', 'nBr', 'nI', 'nO',
                    'nAl', 'nBi', 'nCa', 'nIn', 'nSi', 'nTa', 'nTi', 'nY', 'nZn', 'nZr']

    df_compositions = pd.DataFrame({'mat_id': df['mat_id'].to_numpy()} | {col_name: col for col_name, col in zip(column_names, X.T)} | {'sigma_Li[mS/cm]' : sigmas})

    return df_compositions


def load_structural_data(sigmas_type=SIGMAS_TYPE):
    df_stt = pd.read_csv(WORKDIR / 'Nico_stts_featurized_all_anions_no_sigmas.csv')
    
    if sigmas_type == 'HeMo':
        df_sigmas = pd.read_csv(WORKDIR / f'sigma_Li_{T}K_calc_M3GNet_HeMo_max_intervals.csv')
    else:
        df_sigmas = pd.read_csv(WORKDIR / f'sigma_Li_{T}K_calc_M3GNet.csv', index_col=0)

    return df_stt.merge(df_sigmas, on='mat_id', how='right') 


def merge_compositional_structural_features(df_compositions, df_stt):
    df_compositions.sort_values(by='mat_id', inplace=True)
    df_stt.sort_values(by='mat_id', inplace=True)

    sigmas_compositions = df_compositions['sigma_Li[mS/cm]'].to_numpy()
    sigmas_stt = df_stt['sigma_Li[mS/cm]'].to_numpy()

    assert np.all(sigmas_compositions == sigmas_stt), 'Sigma values do not match!'

    df_all = pd.merge(df_stt.drop(columns=['sigma_Li[mS/cm]']), df_compositions, on='mat_id')
    return df_all
    


# --------------------------------------------------
# Load data
# --------------------------------------------------

feature_types = ['compositional', 'structural', 'all']
model_types = ['random_forest', 'elastic_net']

for feature_type in feature_types:
    print('#'*90)
    print(f'# ----- {feature_type} -----')
    for model_type in model_types:
        print(f'-- {model_type} --')

        df_comps = load_composition_data()
        df_stts = load_structural_data()

        if feature_type == 'compositional':
            X = df_comps.iloc[:,1:-1].to_numpy()
            y = np.log10(df_comps['sigma_Li[mS/cm]'].to_numpy())
        elif feature_type == 'structural':
            X = df_stts.iloc[:,1:-1].to_numpy()
            y = np.log10(df_comps['sigma_Li[mS/cm]'].to_numpy())
        else:
            df_all = merge_compositional_structural_features(df_comps, df_stts)
            X = df_all.iloc[:,1:-1].to_numpy()
            y = np.log10(df_all['sigma_Li[mS/cm]'].to_numpy())

        # If using ElasticNet, rescale data to avoid high-variance features dominating the fit
        if model_type == 'elastic_net':
            scaler = StandardScaler()
            X = scaler.fit_transform(X)


        X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=64)

        # ------------------------------------------
        # Prediction model
        # ------------------------------------------

        if model_type == 'random_forest':
            model = RandomForestRegressor(
                random_state=42,
                n_jobs=-1
            )

            param_grid = {
                "n_estimators": [100, 200, 500],
                "max_depth": [5, 10, None],
                "min_samples_leaf": [1, 3, 5]
            }
        elif model_type == 'elastic_net':
            model = ElasticNet(random_state=42, max_iter=10000000)

            param_grid = {
                "alpha": np.logspace(-4, 2, 20),
                "l1_ratio": np.linspace(0,1,11)
            }
            
        else:
            print(f'Model type {model_type} not recognized!')
            sys.exit()

        search = GridSearchCV(
            model,
            param_grid,
            scoring="neg_root_mean_squared_error",
            cv=10,
            n_jobs=NCPUS,
            verbose=3
        )

        search.fit(X_train, y_train)

        # ------------------------------------------
        # Test performance
        # ------------------------------------------

        y_pred = search.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        r2 = r2_score(y_test, y_pred)

        print(f"RMSE = {rmse:.3f}")
        print(f"R²   = {r2:.3f}")


        
        out_save = MODEL_SAVE_DIR / f'best_model_estimator-{model_type}_{feature_type}.joblib'
        print(f'Saving best model to: {out_save}', flush=True)
        joblib.dump(search.best_estimator_, out_save)
    print('#'*90)
