# Pablo: July 11, 2025
# This script loads pre-processed lists of indexes from MP and phase2 materials to construct 2450 PhaseDiagrams and extract only the energy_above_hull of the 10100 mats of Phase2.

# Needs:
#   perfect_match_datas_ids-for_PD.json: Exact index of 10100mats whose energy_above_hull will be extracted from one of the 2450 PhaseDiagram
#   indexes_MP_datas-for_PD_3501.json: Indexes of all elements (MP and 10100mats) that will be needed to construct of the 2450 PhaseDiagram
ML_level = 'MACE-OMAT'
##########################################################################
from monty.serialization import dumpfn, loadfn
import numpy as np
import os
# from https://docs.materialsproject.org/methodology/materials-methodology/thermodynamic-stability/phase-diagrams-pds
from pymatgen.analysis.phase_diagram import PhaseDiagram
from tqdm import tqdm
##########################################################################
main_directory = os.path.join('/gpfs/groups/gc098/yy1098/')
current_directory = os.path.join(main_directory,'ML_PHASE_DIAGRAM_step4')
ML_directory = os.path.join(current_directory,'FULL_ML')
##########################################################################
# Load 10100 materials entries
datas_entries = loadfn(os.path.join(current_directory,'entries-10100mats-ML_energies.json'))
# Load needed MP entries
mp_entries = loadfn(os.path.join(ML_directory,'entries-3501_mp-for_PD-ML_energies.json'))

datas = loadfn(os.path.join(main_directory,'phase2-resume_v3.json'))

# Generated using 4_generate_only_matchids-PD.py
perfect_match_datas_ids = loadfn('perfect_match_datas_ids-for_PD.json')
indexes_MP_datas = loadfn('indexes_MP_datas-for_PD_3501.json')

# Loop over the 2450 PhaseDiagrams
for mapped_id in tqdm(range(len(perfect_match_datas_ids))):
    # Extract MP indexes and phase2 indexes needed to construct this PhaseDiagram
    indexes_MP, indexes_datas = indexes_MP_datas[mapped_id]
    if indexes_datas is None: 
        # this checks if indexes_datas is None 
        # Skip the construction if not needed
        continue
    # Extract the MP and phase2 entries
    mp_subset_entries = [mp_entries[i] for i in indexes_MP]
    datas_subset_entries = [datas_entries[i] for i in indexes_datas]
    # Construct the PhaseDiagram
    pd = PhaseDiagram(mp_subset_entries + datas_subset_entries)
    # Only extract the energy_above_hull of the perfect_match materials 
    for perfect_match_id in perfect_match_datas_ids[mapped_id]:
        datas['mat_id'][str(perfect_match_id)][f'{ML_level}_energy_above_hull_per_atom'] = pd.get_e_above_hull(datas_entries[perfect_match_id])

# Save it
dumpfn(datas,os.path.join(main_directory,'phase2-resume_v4.json'))
