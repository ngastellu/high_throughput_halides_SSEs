"""Stage 7 - convert the diffusion coefficients to Li conductivities (Nernst-Einstein, mS/cm); writes sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv."""

from pathlib import Path
from json import load
from collections import Counter
import pandas as pd
from tqdm import tqdm
from ase.io import Trajectory
from logging_utils import get_logger
logger = get_logger(__file__)

MAIN_DIR = Path('Test/ML_IONIC_CONDUCTIVITY_step7')
MD_DIR = MAIN_DIR / 'M3GNet-PES_633-Berendsen-Langevin-500k_steps'
kB = 1.38064852E-23 # Bolztmann constant (m^2.kg.s^(-2).K^(-1))
q2 = 2.5669699242381E-38 # Electron charge squared (C^2 = A^2.s^2)
T = 300
md_analysis_json = MAIN_DIR / f'MD_analysis_summary_{T}K_HeMo_max_intervals.json'
md_analysis_data = load(open(md_analysis_json, 'r'))
good_ids = [] # list containing IDs of matls whose D calc yielded no warning
sigmas = [] # list containing sigma_Li of matls stored in `good_ids`

for mat_id, data in tqdm(md_analysis_data.items()):

    if data['r2'] == 0:
        continue

    ii = int(mat_id.split('-')[1])
    D = data['diffusivity'] * 1e-20 / 1e-15 # angstrom^2/fs --> m^2/s

    stt = Trajectory(MD_DIR / str(mat_id) / f'{T}K' / 'md.traj')[0]


    # Multiplying constant at given volume and nLi (A^2.m^(-5).kg^(-1).s^4.K).
    volume = stt.get_volume() * 1e-30 # volume of supercell in m^3
    nLi = Counter(stt.get_atomic_numbers())[3]

    # Ionic conductivity: mS.cm^(-1) = [m^2.s^(-1)] * [A^2.m^(-5).kg^(-1).s^4.K] * K^(-1) = A^2.m^(-2).kg^(-1).s^3
    # Note: We multiply by 10 to simplify the further expression of ionic conductivity in mS.cm^(-1) = 1e-3 S.cm^(-1)
    sigma_param = nLi * q2 * (1/(volume * kB)) * 10
    # Note: sigma = D * constant * 1/T (here T = 300K)

    sigma_Li = D * sigma_param / T

    good_ids.append(ii)
    sigmas.append(sigma_Li)

df = pd.DataFrame({'mat_id': good_ids, 'sigma_Li[mS/cm]': sigmas})

csv_path = MAIN_DIR / 'sigma_Li_300K_calc_M3GNet_HeMo_max_intervals.csv'
logger.info(f'Done computing ionic conductivities! Saving results to: {csv_path}')
df.to_csv(csv_path, index=False)




