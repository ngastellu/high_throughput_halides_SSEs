from pathlib import Path
import numpy as np
import pandas as pd
from qcnico.plt_utils import histogram

DATA_DIR = Path('~/Desktop/simulation_outputs/halides/DIMENSIONALITY_REDUCTION/').expanduser()

df = pd.read_csv(DATA_DIR / 'Nico_stts_featurized_all_anions_no_sigmas.csv')

feature_names = df.columns[1:]
X = np.load(DATA_DIR / 'X_stt_std.npy')

# for x, feature_name in zip(X.T, feature_names):
#     histogram(x, xlabel=feature_name)

y = np.load(DATA_DIR / 'log_y_std.npy')
histogram(y, xlabel='$\sigma$')
