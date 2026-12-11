#!/usr/bin/env python

from pathlib import Path
from collections import Counter
import pandas as pd

DATA_DIR = Path('~/Desktop/simulation_outputs/halides').expanduser()
sigmas_csv = DATA_DIR / 'ML_IONIC_CONDUCTIVITY_step8' / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv'
comps_csv = DATA_DIR / 'DIMENSIONALITY_REDUCTION' / 'compositions_fractions_all_mats.csv'


df_sigmas = pd.read_csv(sigmas_csv)
df_comps = pd.read_csv(comps_csv)

df_comps = df_comps.merge(df_sigmas, on='mat_id', how='right')

counter_nBr = Counter(df_comps['nBr'].tolist())
print(f'{len(counter_nBr) = }')
counter_nCl = Counter(df_comps['nCl'].tolist())
print(f'{len(counter_nCl) = }')
counter_nF = Counter(df_comps['nF'].tolist())
print(f'{len(counter_nF) = }')