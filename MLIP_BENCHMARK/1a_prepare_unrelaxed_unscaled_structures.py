# Nicolas Gastellu: Oct 15, 2025
# This script load the unrelaxed structures and concatenates their POSCARs to a
# 'structures.txt.gz' to be read by the scripts that lauch the ML relaxations.

"""Concatenate the unrelaxed, unscaled benchmark structures into structures.txt.gz for the relaxation scripts."""

import os
import numpy as np
################################################################
from universal_structure_opener import partial_structure_opener, structure_saver
################################################################

def get_structure(structure_id, oxidation_dict):
    mat_id = int(structure_id.split('-')[1])
    stt_id = int(structure_id.split('-')[-1])
    bp_structure_dict = 'Test/Structures_from_blueprints'
    mat_file = os.path.join(bp_structure_dict, f'Base_{mat_id}-structures.txt.gz')
    return partial_structure_opener(mat_file, oxidation_dict=oxidation_dict, start=stt_id, end=stt_id+1)[0]


################################################################
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
################################################################
halides = ['F','Cl','Br','I']

BENCH_DIR = os.path.join('Test','ML_BENCHMARK')
mat_file = os.path.join(BENCH_DIR,'benchmark_structure_ids.txt')
nmats_per_halide = 250
with open(mat_file) as fo:
    structure_ids = fo.readline().split()
halide_ids = np.array([structure_ids[nmats_per_halide*i:nmats_per_halide*(i+1)] for i in range(len(halides))])
################################################################
# Load unrelaxed structure (from blueprints)
mat_stts = [get_structure(structure_id, oxidation_dict) for structure_id in structure_ids]


# How to name the output
output_dir = os.path.join(BENCH_DIR, "Starting_structures","unrelaxed_structures")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)
# Save the scaled structures
structure_saver(filename=os.path.join(output_dir,"structures.txt"),all_stts=mat_stts)

with open(os.path.join(output_dir, 'structure_names.txt'), 'w') as fo:
    for structure_id in structure_ids:
        fo.write(structure_id+'\n')




