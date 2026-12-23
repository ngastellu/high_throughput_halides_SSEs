# Pablo Roseiro: July 09, 2025
# Edited by Nicolas Gastellu, April 10, 2026
# This script allows to post-process the MACE-OMAT relaxation statistics and generate the Materials-summary_step2.json file.
"""Stage 2 - gather the relaxation statistics and write Materials-summary_step2.json."""

from pathlib import Path
import numpy as np
from monty.serialization import dumpfn, loadfn
from tqdm import tqdm
##########################################################################
ML_level = 'MACE-OMAT'
main_directory = Path('Test/')
current_directory = main_directory / 'ML_RELAXATION_step2'
# Load the resume file
data = loadfn(main_directory / 'Materials-summary.json')
##########################################################################
stats_data_dir = current_directory / f'{ML_level}_stats'

for npy in tqdm(stats_data_dir.glob('stats_for_mat_id-*.npy'),total=10100):
    mat_id = npy.stem.split('-')[1]
    stats = np.load(npy,allow_pickle=True)[()]['mat_id']
    try:
        stats = stats[mat_id]
    except KeyError:
        stats = stats[int(mat_id)]
    try:
        times = stats['all_times']
        iters = stats['all_iters']
    except KeyError:
        times = stats['times']
        iters = stats['iters']

    data['mat_id'][mat_id][f'{ML_level}_relaxation_stats'] = {'seconds/structure': {'mean':np.mean(times),'std':np.std(times),'min':np.min(times),'max':np.max(times)},
                                                              'nb_relax_steps' : {'mean':np.mean(iters),'std':np.std(iters),'min':np.min(iters),'max':np.max(iters)}}


dumpfn(data, main_directory / 'Materials-summary_step2.json')




