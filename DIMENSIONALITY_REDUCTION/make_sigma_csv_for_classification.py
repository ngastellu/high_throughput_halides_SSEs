# Writes the conductivities in the format read by featurize_stts.py and add_sigmas_to_features_csv.py
# (columns 'Material' and 'sigma_300K_M3GNet').
# The conductivities are in mS/cm (see ML_IONIC_CONDUCTIVITY_step7/compute_sigma_Li_HeMo_style.py); the superionicity
# threshold used for the logistic regression (sigma_threshold = 5e-2) is expressed in the same unit.
"""Write the MD conductivities in the 'Material' / 'sigma_300K_M3GNet' format expected by the featurization scripts."""

from pathlib import Path
import pandas as pd

MAIN_DIR = Path('Test')
T = 300

df = pd.read_csv(MAIN_DIR / 'ML_IONIC_CONDUCTIVITY_step7' / f'sigma_Li_{T}K_calc_M3GNet_HeMo_max_intervals.csv')
df = df.rename(columns={'mat_id': 'Material', 'sigma_Li[mS/cm]': 'sigma_300K_M3GNet'})
df[['Material', 'sigma_300K_M3GNet']].to_csv(
    MAIN_DIR / 'DIMENSIONALITY_REDUCTION' / 'Previous_results_M3GNet_sigmas.csv', index=False)




