from pathlib import Path
from collections import Counter
import joblib
from monty.serialization import loadfn
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from qcnico.plt_utils import fiddle_plot



# The data sits either in the local copy or on the external drive; use whichever one is plugged in.
PARENT_DIR_CANDIDATES = (Path('~/Desktop/simulation_outputs/halides/DIMENSIONALITY_REDUCTION').expanduser(),
                         Path('/Volumes/D-Rive3/Research/data/halides/DIMENSIONALITY_REDUCTION'))
PARENT_DIR = next((d for d in PARENT_DIR_CANDIDATES if (d / 'Nico_stts_featurized_all_anions_no_sigmas.csv').exists()),
                  PARENT_DIR_CANDIDATES[0])
LOGREG_DIR = PARENT_DIR / 'Nico_logreg_model_performances_HeMo'
SIGMA_THRESHOLD = 1


def get_feature_names(feature_type, drop_nI=True):
    stt_csv = PARENT_DIR / 'Nico_stts_featurized_all_anions_no_sigmas.csv'
    comp_csv = PARENT_DIR / 'compositions_fractions_all_mats.csv'
    if feature_type == 'structural':
        df_stt = pd.read_csv(stt_csv)
        feature_names = list(df_stt.columns[1:])
    elif feature_type == 'compositional':
        df_comp = pd.read_csv(comp_csv)
        feature_names = list(df_comp.columns[1:])
    elif feature_type == 'mixed':
        df_stt = pd.read_csv(stt_csv)
        df_comp = pd.read_csv(comp_csv)
        feature_names = list(df_stt.columns[1:]) + list(df_comp.columns[1:]) 
    else:
        raise ValueError('Unrecognized feature type: ', feature_type)

    if drop_nI:
        try:
            feature_names.remove('nI')    
        except ValueError as e:
            print(e)
    return feature_names

def feature_kind(feature_name):
    """Associates a feature kind to a feature name"""
    if feature_name == 'nLi':
        return 'Li_comp'
    elif feature_name == 'nO':
        return 'O_comp'
    elif feature_name in {'nF', 
                          'nCl', 
                          'nBr', 
                          'nI'}:
        return 'halide_comp'
    elif feature_name[0] == 'n':
        return 'cation_comp'
    elif feature_name in {'SDLC',
                          'LNC',
                          'LLB',
                          'LLSD',
                          'SLPW'}:
        return 'Li_sublattice'
    elif feature_name in {'LBI',
                          'SDLI',
                          'LASD',
                          'SLPE'}:
        return 'Li_anion_interaction'
    elif feature_name in {'AAV',
                          'SPF',
                          'PF'}:
        return 'lattice_packing'
    elif feature_name in {'SBI',
                          'SNC',
                          'ENS'}:
        return 'non_Li_sublattice'
    elif feature_name in {'AFC',
                          'AASD',
                          'VPA'}:
        return 'anion_sublattice'
    elif feature_name in {'RBI',
                          'RNC'}:
        return 'Li_sublattice_stt_ratio'

def rank_feature_importances(fit_coefs, rank_by='magnitude'):
    """For a given set of models obtained from a cross-validation fitting experiment, rank the feature importances based on their fit coefficients.
    most important features. 
    If `rank_by` is set to 'magnitude', then feature importances are ranked by the magnitude of their fit coefs (greater magnitude --> more important feature). 
    If `rank_by` is set to 'variance' then feature importances are ranked by the variance of their fit coefs (lower variance --> more important feature)."""
    avg_fit_coefs = np.mean(fit_coefs, axis=0)
    fit_coef_vars = np.var(fit_coefs, axis=0)
    if rank_by == 'magnitude':
        ii = np.argsort(avg_fit_coefs)[::-1]
    elif rank_by == 'variance':
        ii = np.argsort(fit_coef_vars)
    else:
        raise ValueError('[plot_fit_coef_distribution] Unrecognized value for "rank_by" argument: ', rank_by)
    return fit_coefs[:, ii]


def plot_fit_coef_distribution(fit_coefs, feature_names, color_violin='#EC1557', jitter=0.01, ax=None,show_xlabel=True,show=True):
    df_coefs = pd.DataFrame({fn: c for fn, c in zip(feature_names, fit_coefs.T)})
    if show_xlabel:
        xlabel = 'Feature $f$'
    ylabel = 'Fit coefficient $\\theta_f$'
    fiddle_plot(df_coefs, color_violin=color_violin, jitter=jitter, ax=ax, xlabel=xlabel, ylabel=ylabel, show=show)




class LogRegModelsNFeatures:
    def __init__(self, feature_type, sigma_threshold=SIGMA_THRESHOLD):
        self.feature_type = feature_type
        if feature_type == 'structural':
            self.nfeatures = 2
        elif feature_type == 'compositional':
            self.nfeatures = 5
        elif feature_type == 'mixed':
            # self.nfeatures = 8
            self.nfeatures = 7
        else:
            raise ValueError('Unrecognized feature type: ', feature_type)

        if LOGREG_DIR.parts[1] == 'Users':
            self.datadir = LOGREG_DIR / feature_type / f'sigma_threshold_{sigma_threshold}' / f'top_models_{self.nfeatures}_features'
        else:
            self.datadir = LOGREG_DIR / feature_type / f'sigma_threshold_{sigma_threshold}' / 'random_seed_64' / f'top_models_{self.nfeatures}_features'
            if not self.datadir.exists():
                # some of the runs wrote their top models one level deeper, under a repeated sigma_threshold dir
                self.datadir = self.datadir.parent / f'sigma_threshold_{sigma_threshold}' / self.datadir.name

        summary_data = loadfn(self.datadir / 'summary_info.json')
        self.nmodels = len(summary_data)

        self.feature_sets = np.zeros((self.nmodels, self.nfeatures), dtype='int')
        self.model_inds = np.zeros(self.nmodels, dtype='int')
        k = 0
        for imodel, model_dat in summary_data.items():
            self.model_inds[k] = int(imodel)
            self.feature_sets[k] = model_dat['features']
            k+=1

        self.feature_counter = Counter(self.feature_sets.flatten())

    def features_dict(self, drop_nI=True):
        feature_names = get_feature_names(self.feature_type, drop_nI=drop_nI)
        features_dict = {}
        for imodel, feature_inds in zip(self.model_inds, self.feature_sets):
            features_dict[imodel] = {'feature_inds': feature_inds,
                                          'feature_names': [feature_names[i] for i in feature_inds]}
        self.features_dict = features_dict
        return self.features_dict

    def load_models(self):
        models = [joblib.load(self.datadir / f'model-{i}'/ 'models.joblib') for i in self.model_inds]
        self.models = models
        return models

    def validation_scores(self):
        return [np.load(self.datadir / f'model-{i}' / 'validation_scores.npy') for i in self.model_inds]

    def instabilities(self):
        return np.vstack([np.load(self.datadir / f'model-{i}' / 'instabilities.npy')[:,0] for i in self.model_inds])

    def coefs_dict(self):
        try:
            all_models = self.models # list of lists (outer --> different feature sets; inner --> different CV folds)
        except:
            self.load_models()
            all_models = self.models

        all_feature_names = get_feature_names(self.feature_type)

        out = {}
        for imodel, features, models in zip(self.model_inds, self.feature_sets, all_models):
            feature_names = [all_feature_names[i] for i in features]
            models_coefs = np.vstack([m['model'].coef_[0] for m in models]).T
            coefs_sub_dict = {fn: coefs for fn, coefs in zip(feature_names, models_coefs)}
            models_intercepts = np.array([m['model'].intercept_[0] for m in models])
            coefs_sub_dict['intercept'] = models_intercepts
            out[imodel] = coefs_sub_dict
        return out

    def coefs_var_dict(self):
        try:
            all_models = self.models # list of lists (outer --> different feature sets; inner --> different CV folds)
        except:
            self.load_models()
            all_models = self.models

        all_feature_names = get_feature_names(self.feature_type)

        out = {}
        for imodel, features, models in zip(self.model_inds, self.feature_sets, all_models):
            feature_names = [all_feature_names[i] for i in features]
            coef_vars = np.var(np.vstack([m['model'].coef_[0] for m in models]), axis=0).T
            coefs_sub_dict = {fn: vars for fn, vars in zip(feature_names, coef_vars)}

            intercept_vars = np.var([m['model'].intercept_[0] for m in models])

            coefs_sub_dict['intercept'] = intercept_vars
            out[imodel] = coefs_sub_dict

        self.fit_coefs_dict = out
        return out
            

    def common_features_to_all(self):
        return [f for f, c in self.feature_counter.most_common() if c == self.nmodels]
        

    def concatenate_common_feature_coefs(self, n_most_common=1):
        all_feature_names = get_feature_names(self.feature_type)
        if n_most_common == 1:
            common_ifeatures = self.common_features_to_all()
        else:
            common_ifeatures = [c[0] for c in self.feature_counter.most_common()[:n_most_common]]
        common_features = [all_feature_names[i] for i in common_ifeatures]
        all_coefs_dicts = self.coefs_dict()

        common_coefs_dict = {fn: [] for fn in common_features}
        for coefs_dict in all_coefs_dicts.values():
            for fn, cd in coefs_dict.items():
                if fn in common_coefs_dict.keys():
                    common_coefs_dict[fn].append(cd)

        for fn, coefs_arrs in common_coefs_dict.items():
            common_coefs_dict[fn] = np.hstack(coefs_arrs)

        return common_coefs_dict

    def concatenate_single_feature(self, ifeature):
        try:
            coefs_dict = self.fit_coefs_dict
        except:
            coefs_dict = self.coefs_dict()

        all_feature_names = get_feature_names(self.feature_type)
        feature_name = all_feature_names[ifeature]

        return np.hstack([coefs_dict[self.model_inds[i]][feature_name] for i in (self.feature_sets == ifeature).nonzero()[0]])

    def fit_coefs_dataframe(self):
        """Construct a Pandas DataFrame where each row corresponds to the fit coefficient of one of the models (NOT averaged over CV folds), and containing the following columns:
            - model index
            - fold_index
            - feature name
            - feature kind
            - fit coefficient associated with that feature."""
        all_coefs_dicts = self.coefs_dict()

        rows = []
        for imodel, coefs_sub_dict in all_coefs_dicts.items():
            feature_names = [fn for fn in coefs_sub_dict if fn != 'intercept']
            all_coefs = np.vstack([coefs_sub_dict[fn] for fn in feature_names]) # shape (n_features, n_folds)
            all_coefs_and_intercept = np.vstack(list(coefs_sub_dict.values())) # shape (n_features + 1, n_folds)
            fold_norms = np.linalg.norm(all_coefs_and_intercept, axis=0) # shape (n_folds,); norm across features + intercept, for each fold
            normd_weights = all_coefs / fold_norms[None,:]
            for i, feature_name in enumerate(feature_names):
                kind = feature_kind(feature_name)
                for k, c in enumerate(coefs_sub_dict[feature_name]):
                    rows.append({
                        'model_index': imodel,
                        'fold_index': k,
                        'feature_name': feature_name,
                        'feature_kind': kind,
                        'fit_coefficient': c,
                        'normalized_fit_weight': normd_weights[i, k]
                    })

        return pd.DataFrame(rows, columns=['model_index', 'fold_index', 'feature_name', 'feature_kind', 'fit_coefficient', 'normalized_fit_weight'])

    def dominant_feature_kinds(self):
        """Construct a Pandas DataFrame with one row per model, giving the feature kind whose total normalized fit weight
        (summed over all features of that kind and all CV folds) has the largest absolute value for that model. Columns:
            - model index
            - feature kind
            - total (signed) normalized fit weight of that feature kind."""
        df = self.fit_coefs_dataframe()
        totals = df.groupby(['model_index', 'feature_kind'], as_index=False)['normalized_fit_weight'].sum()
        totals['abs_total'] = totals['normalized_fit_weight'].abs()
        idominant = totals.groupby('model_index')['abs_total'].idxmax()
        return totals.loc[idominant].drop(columns='abs_total').reset_index(drop=True)


                


if __name__ == "__main__":

    feature_types = ['structural', 'compositional', 'mixed']
    # For each count, how many features? (e.g. how many features are present in only 1 top-scoring model?)
    for ft in feature_types:
        logreg_run = LogRegModelsNFeatures(ft)
        count_counter = Counter([tup[1] for tup in logreg_run.feature_counter.most_common()]).most_common() # nb of times a given count comes up
        counts = [x[1] for x in count_counter]
        fig, ax = plt.subplots()
        ax.bar(range(len(counts)), counts)
        ax.set_xticks(range(len(counts)), labels=[str(x[0]) for x in count_counter])
        ax.set_xlabel('Feature occurrence')
        ax.set_ylabel('# of features')
        ax.set_title(ft)
        plt.show()
