from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path('~/Desktop/simulation_outputs/halides/DIMENSIONALITY_REDUCTION/').expanduser()

comp_vectors = np.load(DATA_DIR / 'compositions_fractions_vectors.npy')
mat_ids = np.arange(10100)
# df_sigmas = pd.read_csv(DATA_DIR / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv')


column_names = ['nLi',
                'nF', 'nCl', 'nBr', 'nI', 'nO',
                'nAl', 'nBi', 'nCa', 'nIn', 'nSi', 'nTa', 'nTi', 'nY', 'nZn', 'nZr']

df_compositions = pd.DataFrame({'mat_id': mat_ids} | {col_name: col for col_name, col in zip(column_names, comp_vectors.T)})
# df_all = df_compositions.merge(df_compositions, on='mat_id', how='right')


df_compositions.to_csv(DATA_DIR / 'compositions_fractions_all_mats.csv', index=False)