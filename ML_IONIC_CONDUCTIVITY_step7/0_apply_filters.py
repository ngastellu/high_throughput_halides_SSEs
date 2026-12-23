"""Stage 7 - apply the bandgap, energy-above-hull and electrochemical-window filters; writes the list of candidates (399_candidates.txt)."""

import os
from monty.serialization import loadfn
from logging_utils import get_logger
logger = get_logger(__file__)
dic = loadfn('Test/Materials-summary_step6.json')
# Chosen filters
filter_BG = 3.0
filter_Ehull = 0.070
filter_Ered = 2.0
filter_Eox = 4.0

list_BG = []
index_BG = []
for key in dic['mat_id']:
    BG = dic['mat_id'][key]['bandgap_MEGNet-HSE']
    if BG > filter_BG:
        list_BG.append(BG)
        index_BG.append(key)

list_hull = []
index_hull= []
for key in index_BG:
    Ehull = dic['mat_id'][key]['MACE-OMAT_energy_above_hull_per_atom']
    if Ehull <= filter_Ehull:
        list_hull.append(Ehull)
        index_hull.append(key)

list_ESW= []
index_ESW= []
for key in index_hull:
    try:
        Ered = dic['mat_id'][key]['ESW']['fullML_MACE-OMAT']['70meV_per_atom'][0][0]
        Eox = dic['mat_id'][key]['ESW']['fullML_MACE-OMAT']['70meV_per_atom'][1][0]
        if Ered <= filter_Ered and Eox >= filter_Eox:
            list_ESW.append(float(Eox-Ered))
            index_ESW.append(key)
    except (KeyError, IndexError, TypeError):
        continue
logger.info('%s', len(index_ESW))


# Save the list of candidates selected by the filters; it is used as input of the MD step (run_MD_pipeline.py) and of the subsequent analyses
_candidates_file = os.path.join('Test', 'ML_IONIC_CONDUCTIVITY_step7', '399_candidates.txt')
with open(_candidates_file, 'w') as _fo:
    _fo.write('\n'.join(str(int(_i)) for _i in index_ESW) + '\n')
logger.info(f'{len(index_ESW)} candidates written to {_candidates_file}')




