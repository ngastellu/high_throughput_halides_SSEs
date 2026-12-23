"""Cross-validated regression of sigma(Li) on composition or structural descriptors (random forest and elastic net)."""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import (
    mean_squared_error,
    r2_score
)
from logging_utils import get_logger
logger = get_logger(__file__)
DATA_DIR = Path('Test/DIMENSIONALITY_REDUCTION')
T = 300
NCPUS = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1))
logger.info(f'Running on {NCPUS = }')

def load_composition_data(fractional_compositions=True):
    X = np.load(DATA_DIR / 'compositions_vector.npy')
    df = pd.read_csv(Path('Test/ML_IONIC_CONDUCTIVITY_step7') / f'sigma_Li_{T}K_calc_M3GNet_HeMo_max_intervals.csv')
    ii = df['mat_id'].to_numpy() # row k of compositions_vector.npy is mat_id k
    sigmas = df['sigma_Li[mS/cm]'].to_numpy()
    X = X[ii]

    if fractional_compositions:
        X = X.astype('float') / X.sum(axis=1)[:,None]

    column_names = ['nLi',
                    'nF', 'nCl', 'nBr', 'nI', 'nO',
                    'nAl', 'nBi', 'nCa', 'nIn', 'nSi', 'nTa', 'nTi', 'nY', 'nZn', 'nZr']

    df_compositions = pd.DataFrame({'mat_id': df['mat_id'].to_numpy()} | {col_name: col for col_name, col in zip(column_names, X.T)} | {'sigmas_Li[mS/cm]' : sigmas})
    return df_compositions

feature_types = ['compositional', 'structural', 'all']
model_types = ['random_forest', 'elastic_net']

for feature_type in feature_types:
    logger.info('%s', '#'*90)
    logger.info(f'# ----- {feature_type} -----')
    for model_type in model_types:
        logger.info(f'-- {model_type} --')
        df_compositions = load_composition_data()
        df_stt_features = pd.read_csv(DATA_DIR / 'Structures_featurized_all_anions_sigmas.csv')

        if feature_type == 'compositional':
            X = df_compositions.iloc[:,1:-1]
            y = np.log10(np.abs(df_compositions.iloc[:,-1].to_numpy()))

        elif feature_type == 'structural':
            X = df_stt_features.iloc[:,1:-1]
            y = np.log10(np.abs(df_stt_features.iloc[:,-1].to_numpy()))

        else:
            # The target column of df_compositions is excluded, otherwise it would end up among the features (leakage)
            merge_cols = ['mat_id'] + [col for col in df_compositions.columns if col not in df_stt_features.columns and col != 'sigmas_Li[mS/cm]']
            df_all = df_stt_features.merge(df_compositions[merge_cols], on='mat_id', how='left')
            # Move the target column (the last column of df_stt_features) to the end of the dataframe
            sigma_col = df_stt_features.columns[-1]
            df_all = df_all[[col for col in df_all.columns if col != sigma_col] + [sigma_col]]
            logger.info('%s', df_all.columns)
            X = df_all.iloc[:,1:-1]
            y = np.log10(np.abs(df_all.iloc[:,-1].to_numpy()))

        # If using ElasticNet, rescale data to avoid high-variance features dominating the fit
        if model_type == 'elastic_net':
            scaler = StandardScaler()
            X = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=64)

        # Prediction model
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
            model = ElasticNet(random_state=42, max_iter=100000)
            param_grid = {
                "alpha": np.logspace(-4, 2, 20),
                "l1_ratio": np.linspace(0,1,11)
            }
        else:
            logger.info(f'Model type {model_type} not recognized!')
            sys.exit()
        search = GridSearchCV(
            model,
            param_grid,
            scoring="neg_root_mean_squared_error",
            cv=5,
            n_jobs=NCPUS,
            verbose=3
        )
        search.fit(X_train, y_train)

        # Test performance
        y_pred = search.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        logger.info(f"RMSE = {rmse:.3f}")
        logger.info(f"R2   = {r2:.3f}")
        out_save = DATA_DIR / f'best_model_estimator-{model_type}_{feature_type}.joblib'
        logger.info(f'Saving best model to: {out_save}')
        joblib.dump(search.best_estimator_, out_save)
    logger.info('%s', '#'*90)




