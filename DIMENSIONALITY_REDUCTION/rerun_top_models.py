from pathlib import Path
from itertools import combinations
import joblib
from monty.serialization import dumpfn
from tqdm import  tqdm
import numpy as np
from sklearn.model_selection import LeaveOneOut, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from utils_feature_selection import parse_data, mixed_combination_from_index 

"""Purpose of this script is to re-run top models for a given feature type/feature subset size, in order to save more info
on each of these models (stability, fit coefs)."""


RANDOM_SEED = 64
LOGREG_DIR = Path('~/scratch/DIMENSIONALITY_REDUCTION/Nico_logreg_model_performances_HeMo/').expanduser()
SIGMA_THRESHOLD = 1
LOG_LOSS_EPS=1e-15

STT_FEATURES_CSV = Path('~/scratch/DIMENSIONALITY_REDUCTION/Nico_stts_featurized_all_anions_no_sigmas.csv').expanduser()
COMP_FEATURES_CSV = Path('~/scratch/DIMENSIONALITY_REDUCTION/compositions_fractions_all_mats.csv').expanduser()
SIGMAS_CSV = Path('~/scratch/ML_IONIC_CONDUCTIVITY_step8/sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv').expanduser()

def per_sample_log_loss(model, X, y, eps=LOG_LOSS_EPS):
    """Log loss of each sample in (X, y) under a fitted binary classifier."""
    p = np.clip(model.predict_proba(X)[:, 1], eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def rerun_top_models(feature_type, nfeatures):
    parent_dir = LOGREG_DIR / feature_type / f'sigma_threshold_{SIGMA_THRESHOLD}' / f'random_seed_{RANDOM_SEED}'
    data_dir = parent_dir / f'{nfeatures}_features' / '176folds'
    work_dir = parent_dir / f'top_models_{nfeatures}_features'
    if not work_dir.exists():
        Path.mkdir(work_dir)

    val_scores = np.load(data_dir / 'all_scores.npy')[:,1]
    top_scoring_feature_combo_inds = (val_scores == val_scores.max()).nonzero()[0]

    if feature_type == 'all':
        X_stt, y = parse_data(STT_FEATURES_CSV, SIGMAS_CSV, SIGMA_THRESHOLD)
        X_comp, y = parse_data(COMP_FEATURES_CSV, SIGMAS_CSV, SIGMA_THRESHOLD)
        X = np.concatenate((X_stt, X_comp), axis=1)
        nfeatures_stt = X_stt.shape[1]
        nfeatures_comp = X_comp.shape[1]
        top_scoring_feature_combos = [mixed_combination_from_index(nfeatures_stt, nfeatures_comp, nfeatures, k) for k in top_scoring_feature_combo_inds]
    elif feature_type == 'all_anions':
        X, y = parse_data(STT_FEATURES_CSV, SIGMAS_CSV, SIGMA_THRESHOLD)
        nfeatures_stt = X.shape[1]
        top_scoring_feature_combos = np.array(list(combinations(range(nfeatures_stt), nfeatures)))[top_scoring_feature_combo_inds]
    else:
        X, y = parse_data(COMP_FEATURES_CSV, SIGMAS_CSV, SIGMA_THRESHOLD)
        nfeatures_comp = X.shape[1]
        top_scoring_feature_combos = np.array(list(combinations(range(nfeatures_comp), nfeatures)))[top_scoring_feature_combo_inds]

    pipeline = Pipeline(steps=[('scaler', StandardScaler()), ('model', LogisticRegression(random_state=RANDOM_SEED, max_iter=10000))])
    cv = LeaveOneOut()

    summary_data = {}
    for k, feature_combo in tqdm(zip(top_scoring_feature_combo_inds, top_scoring_feature_combos), total=len(top_scoring_feature_combos)):
        save_dir = work_dir / f'model-{k}'
        Path.mkdir(save_dir, exist_ok=True)
        X_s = X[:,feature_combo]
        cv_out = cross_validate(pipeline, X_s, y, cv=cv, return_estimator=True)
        models = cv_out['estimator']
        val_scores = cv_out['test_score']
        instabilities = np.var([m.predict_proba(X_s) for m in models],axis=1) # keep resolutions over samples
        val_log_losses = np.zeros(X_s.shape[0])
        for m, (ii_tr, ii_val) in zip(models, cv.split(X, y)):
            val_log_losses[ii_val] = per_sample_log_loss(m, X_s[ii_val], y[ii_val])

        joblib.dump(models, save_dir / 'models.joblib')
        np.save(save_dir / 'instabilities.npy', instabilities)
        np.save(save_dir / 'validation_scores.npy', val_scores)
        np.save(save_dir / 'held_out_log_loss.npy', val_log_losses)
        summary_data[int(k)] = {'features': feature_combo, 'avg_val_score': np.mean(val_scores)}

    dumpfn(summary_data, work_dir / 'summary_info.json')

if __name__ == '__main__':
    # feature_types = ['all_anions', 'compositions', 'all']
    # optimal_nfeatures = [2, 5, 8]
    feature_types = ['all']
    optimal_nfeatures = [7]
    for feature_type, n in zip(feature_types, optimal_nfeatures):
        print(f'\n--- {feature_type} --> {n} ---')
        rerun_top_models(feature_type, n)
