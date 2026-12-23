# Pablo Roseiro: July 18, 2025
# This script load the unrelaxed structures and rescales their volume

"""Load the unrelaxed benchmark structures and rescale their volume; writes structures.txt.gz and structure_names.txt."""

import os
import shutil
import numpy as np
################################################################
from universal_structure_opener import universal_structure_opener, structure_saver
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
mat_stts = universal_structure_opener(
        filename=os.path.join(BENCH_DIR, "Starting_structures","unrelaxed_structures", "structures.txt.gz"),
        oxidation_dict=oxidation_dict,
        compressed=True
    )
# Load the DFT datas (EDIFFGp)

# How to name the output
output_dir = os.path.join(BENCH_DIR, "Starting_structures","unrelaxed_structures-scaled")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

if not os.path.exists(os.path.join(output_dir, 'structure_names.txt')):
    shutil.copy(os.path.join(BENCH_DIR,'Starting_structures','unrelaxed_structures','structure_names.txt'), output_dir)



# Calculate the average volume for each dominating halide
# Possibility to modify it by +/- 100A3
average_hal_volume = [486.0, 888.0, 1067.0, 1370.0]



with open(os.path.join(output_dir, "structure_names.txt"),'r') as f:
    mat_names = f.read().splitlines()

# Scale the lattice of each mat depending in which halide they are
for i in range(len(mat_stts)):
    mat_id = mat_names[i]
    which_hal_id = [j for j in range(len(halide_ids)) if mat_id in halide_ids[j]]
    mat_stts[i] = mat_stts[i].scale_lattice(average_hal_volume[which_hal_id[0]])


# Save the scaled structures
structure_saver(filename=os.path.join(output_dir,"structures.txt"),all_stts=mat_stts)




