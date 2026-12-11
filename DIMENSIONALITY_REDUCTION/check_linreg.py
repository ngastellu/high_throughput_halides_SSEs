from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from utils_feature_selection import parse_data



DATA_DIR = Path('~/Desktop/simulation_outputs/halides/DIMENSIONALITY_REDUCTION/').expanduser()
stt_csv = DATA_DIR / 'Nico_stts_featurized_all_anions_no_sigmas.csv'
sigmas_csv = DATA_DIR / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv'
RANDOM_SEED = 64

standardize_x = True
standardize_y = False
log_y = True
sigma_threshold = None

X, y = parse_data(stt_csv, sigmas_csv, sigma_threshold=sigma_threshold, standardize_x=standardize_x, standardize_y=standardize_y, log_y=log_y)
model_dir = DATA_DIR / 'Nico_linreg_model_performances_HeMo/all_anions/5_features/10folds'

rorqual_coefs = np.load(model_dir / "best_linreg_coefs.npy")

summary_dict = json.load(open(model_dir / "best_model_info.json"))
ifeatures = summary_dict['features']

X = X[:,ifeatures]

lr = LinearRegression()
lr.fit(X,y)
print(lr.score(X,y))


print(f'Local coefs = {lr.coef_}')
print('---------')
print(f'Rorqual coefs = {rorqual_coefs}')

ypred = lr.predict(X)

plt.plot(y, ypred, 'ro', alpha=0.5)
plt.xlabel('$\sigma_{MD}$')
plt.ylabel('$\sigma_{lr}$')
plt.show()


