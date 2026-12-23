# This script allows to post-process the ESW raw datas to extract the (E_red, E_min) and update the resume file.
"""Stage 6 - extract the reduction and oxidation limits from the raw ESW data and write Materials-summary_step6.json."""

ML_level = 'MACE-OMAT'
from monty.serialization import dumpfn, loadfn
import os
from tqdm import tqdm

main_directory = os.path.join('Test')
current_directory = os.path.join(main_directory,'ML_ESW_step6')
# Load the resume file
data = loadfn(os.path.join(main_directory,'Materials-summary_step5.json'))
# Criteria (energy_above_hull_per_atom: meV/atom) to consider a material is still thermodynamically stable
energy_criteria = 70 # meV/atom
# Loads the ESW raw datas
ESW_datas = loadfn(os.path.join(current_directory,'Materials-summary_ESW_datas.json'))['mat_id']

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
    except (ValueError, TypeError):
        esw_range = False

    data['mat_id'][mat_id]['ESW'] = {f'fullML_{ML_level}':{f'{energy_criteria}meV_per_atom': esw_range}}


dumpfn(data,os.path.join(main_directory,'Materials-summary_step6.json'))




