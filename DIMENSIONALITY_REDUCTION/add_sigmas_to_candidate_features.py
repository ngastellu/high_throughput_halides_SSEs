# Adds the M3GNet ionic conductivities (He-Mo analysis) to the structural features of the 399 candidates.
# Output: Structures_featurized_all_anions_sigmas.csv (mat_id, 20 features, sigma as LAST column),
# read by regression_pipeline_simple.py. Materials without a valid fit (not in the sigma CSV) are dropped.
"""Merge the Li conductivities of the MD step with the structural features of the candidates.

Output: Structures_featurized_all_anions_sigmas.csv, read by regression_pipeline_simple.py."""

from pathlib import Path
import pandas as pd
from logging_utils import get_logger
logger = get_logger(__file__)

MAIN_DIR = Path('Test')
CURRENT_DIR = MAIN_DIR / 'DIMENSIONALITY_REDUCTION'
T = 300

features = pd.read_csv(CURRENT_DIR / 'Structures_featurized_all_anions_no_sigmas.csv')
sigmas = pd.read_csv(MAIN_DIR / 'ML_IONIC_CONDUCTIVITY_step7' / f'sigma_Li_{T}K_calc_M3GNet_HeMo_max_intervals.csv')
sigmas = sigmas[['mat_id', 'sigma_Li[mS/cm]']]

df = features.merge(sigmas, on='mat_id', how='inner')
logger.info(f'{len(df)} / {len(features)} candidates have a conductivity.')
df.to_csv(CURRENT_DIR / 'Structures_featurized_all_anions_sigmas.csv', index=False)




