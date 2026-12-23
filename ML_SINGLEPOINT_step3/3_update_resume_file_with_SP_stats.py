# Pablo Roseiro: July 09, 2025
# This script allows to post-process the MACE-OMAT single-point statistics and generate the Materials-summary_step3.json file.
"""Stage 3 - gather the single-point statistics and write Materials-summary_step3.json."""

from pathlib import Path
import numpy as np
from monty.serialization import dumpfn, loadfn
from tqdm import tqdm
##########################################################################
ML_level = 'MACE-OMAT'
main_directory = Path('Test')
current_directory = main_directory / 'ML_SINGLEPOINT_step3'
# Load the resume_times file
data = loadfn(main_directory / 'Materials-summary_step2.json')['mat_id']
##########################################################################
# Load the statistics of MACE-OMAT single-pt calc
stats_data_dir = current_directory / f'{ML_level}_stats'

for npy in tqdm(stats_data_dir.glob('stats_for_mat_id-*.npy'),total=10100):
    mat_id = npy.stem.split('-')[1]
    stats = np.load(npy,allow_pickle=True)[()]['mat_id']
    try:
        stats = stats[mat_id]
    except KeyError:
        stats = stats[int(mat_id)]
    times = stats['all_times']

    data[mat_id][f'{ML_level}_SP_stats'] = {'seconds/structure': {'mean':np.mean(times),'std':np.std(times),'min':np.min(times),'max':np.max(times)}}


dumpfn({'mat_id':data}, main_directory / 'Materials-summary_step3.json')




