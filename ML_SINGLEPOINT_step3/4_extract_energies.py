# This script reads all the -energy.txt files and concanate them into one json file, for future post-processing.
"""Stage 3 - concatenate the single-point energy files into Materials-energy_<MLIP>.json."""

from monty.serialization import dumpfn, loadfn
import os
main_directory = os.path.join('Test')
saving_directory = os.path.join(main_directory,'ML_SINGLEPOINT_step3')
# Load the resume file
data = loadfn(os.path.join(main_directory,'Materials-summary_step3.json'))['mat_id']
ML_level = 'MACE-OMAT'

datas = {}
# Loop over the 10100 mats
for i in data:
    datas[i] = {'energy':{}}
    energy_file = os.path.join(saving_directory,ML_level,f'{ML_level}_{i}-energy.txt')
    if not os.path.isfile(energy_file):
        # Energy files generated with an earlier version of energy_saver (SP_mpi.py) carry a doubled suffix: '-energy.txt-energy.txt'
        energy_file = energy_file + '-energy.txt'
    with open(energy_file,'r') as f:
        lines = f.read().splitlines()[1:-1]
        new = [float(i) for i in lines]
        datas[i]['energy'] = new


dumpfn({'mat_id':datas},os.path.join(saving_directory,f'Materials-energy_{ML_level}.json'))




