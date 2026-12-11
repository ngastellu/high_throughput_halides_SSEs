# Pablo: July 15, 2025
# This script allows to post-process the ESW raw datas to extract the (E_red, E_min) and update the phase2-resume_v7.json file.
ML_level = 'MACE-OMAT'
##########################################################################
from monty.serialization import dumpfn, loadfn
import numpy as np
import os
from tqdm import tqdm
##########################################################################
main_directory = os.path.join('/gpfs/groups/gc098/yy1098')
current_directory = os.path.join(main_directory,'ML_ESW_step7')
# Load the resume file
data = loadfn(os.path.join(main_directory,'phase2-resume_v5.json'))
##########################################################################
# Criteria (energy_above_hull_per_atom: meV/atom) to consider a material is still thermodynamically stable
energy_criteria = 70 # meV/atom
# Loads the ESW raw datas
ESW_datas = loadfn(os.path.join(current_directory,f'phase2-resume_ESW_datas_v7.json'))['mat_id']

for mat_id in tqdm(ESW_datas):
    # Loop over the (potential, energy_above_hull_per_atom_at_given_potential) list
    stable_range = []
    for potential,energy_above_hull in ESW_datas[mat_id]['ESW']['potentials_and_energies_above_hulls_per_atom_fullML']:
        if energy_above_hull < energy_criteria/1000:
            stable_range.append([potential,energy_above_hull])
    # Extract E_red (min) and E_ox (max). If list is empty, sets False.
    try:
        E_red, E_ox = min(stable_range), max(stable_range)
        esw_range = [E_red,E_ox]
    except:
        esw_range = False

    data['mat_id'][mat_id]['ESW'] = {f'fullML_{ML_level}':{f'{energy_criteria}meV_per_atom': esw_range}}


dumpfn(data,os.path.join(main_directory,f'phase2-resume_v7.json'))
