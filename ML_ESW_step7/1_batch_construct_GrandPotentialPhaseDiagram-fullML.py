# Pablo: July 15, 2025
# This script loads pre-processed lists of indexes from MP and phase2 materials to construct 2450 GrandPotentialPhaseDiagrams and extract only the energy_above_hull of the 10100 mats of Phase2.

# Needs:
#   perfect_match_datas_ids-for_PD.json: Exact index of 10100mats whose energy_above_hull will be extracted from one of the 2450 GrandPotentialPhaseDiagrams (from ML_PHASE_DIAGRAM_step4)
#   indexes_MP_datas-for_PD_3501.json: Indexes of all elements (MP and 10100mats) that will be needed to construct of the 2450 GrandPotentialPhaseDiagrams (from ML_PHASE_DIAGRAM_step4)
ML_level = 'MACE-OMAT'
##########################################################################
from monty.serialization import dumpfn, loadfn
import numpy as np
import os
##########################################################################
# from https://docs.materialsproject.org/methodology/materials-methodology/thermodynamic-stability/phase-diagrams-pds
from pymatgen.analysis.phase_diagram import GrandPotentialPhaseDiagram
##########################################################################
main_directory = os.path.join('/gpfs/groups/gc098/yy1098/')
phase_diagram_directory = os.path.join(main_directory,'ML_PHASE_DIAGRAM_step4')
current_directory = os.path.join(main_directory,'ML_ESW_step7')
##########################################################################
# Make a batch of 10 GPPDs. The batch_id is given by PD_nb
# Note: If (PD_nb+1)*10 > total_nb_PDs, the end value gets corrected
batch_size = 10
PD_nb = int(os.environ['PD_nb'])
start,stop=PD_nb*batch_size,(PD_nb+1)*batch_size
##########################################################################
# Load 10100 materials entries
datas_entries = loadfn(os.path.join(phase_diagram_directory,'entries-10100mats-ML_energies.json'))
# Load needed MP entries
mp_entries = loadfn(os.path.join(phase_diagram_directory,'FULL_ML','entries-3501_mp-for_PD-ML_energies.json'))

datas = loadfn(os.path.join(main_directory,'phase2-resume_v5.json'))

# Generated using 4_generate_only_matchids-PD.py in ML_PHASE)_DIAGRAM_step4
perfect_match_datas_ids = loadfn(os.path.join(phase_diagram_directory,'perfect_match_datas_ids-for_PD.json'))
indexes_MP_datas = loadfn(os.path.join(phase_diagram_directory,'indexes_MP_datas-for_PD_3501.json'))
# Check if the end integer of the batch size is higher than the total number of GrandPotentialPhaseDiagrams. If yes, correct the end integer.
if stop > len(indexes_MP_datas):
    stop = len(indexes_MP_datas)
    print(f'We set stop to {stop} because it is the list size')

# Loop over the batch of 10 GrandPotentialPhaseDiagrams
for mapped_id in range(start,stop):
    # Extract MP indexes and phase2 indexes needed to construct this PhaseDiagram
    indexes_MP, indexes_datas = indexes_MP_datas[mapped_id]
    if indexes_datas is None: 
        # this checks if indexes_datas is None 
        # Skip the construction if not needed
        continue
    mp_subset_entries = [mp_entries[id] for id in indexes_MP]
    datas_subset_entries = [datas_entries[id] for id in indexes_datas]
    # Prepare the 'ESW' dictionary key for the concerned materials. Initialize a list that will consist in [(potential,energy_above_hull_at_given_potential)]*601
    for perfect_match_id in perfect_match_datas_ids[mapped_id]:
        datas['mat_id'][str(perfect_match_id)]['ESW'] = {'potentials_and_energies_above_hulls_per_atom_fullML':[]}
    # Loop from 6V to 0V vs Li electrode, with step if 0.01V. To do so, we vary the potential of Li metal.
    for h in np.arange(-7.91,-1.90,0.01):
        # Construct the GrandPotentialPhaseDiagram, with a given 'h' potential of Li metal
        gppd = GrandPotentialPhaseDiagram(mp_subset_entries + datas_subset_entries, {'Li':h})
        # Extract the modified entries from GPPD
        gppd_entries = gppd.entries
        # The below 4 lines allow one to find the index of the "perfect_match_id" entry.
        # Note: Constructing GPPD modifies the original entries and reorder the list of entries. One cannot consider index 10 (original entry) corresponds to index 10 (gppd.entries)
        gppd_original_entries = [i.original_entry for i in gppd.entries]
        perfect_entry_id_in_gppd = []
        for perfect_match_id in perfect_match_datas_ids[mapped_id]:
            perfect_entry_id_in_gppd.append((gppd_entries[gppd_original_entries.index(datas_entries[perfect_match_id])],perfect_match_id))
        # Only extract the energy_above_hull at a given h potential of Li of the perfect_match materials
        for ii in range(len(perfect_match_datas_ids[mapped_id])):
            entry, perfect_match_id = perfect_entry_id_in_gppd[ii]
            E_above_hull = round(gppd.get_e_above_hull(entry),3)
            # Update the data list
            datas['mat_id'][str(perfect_match_id)]['ESW']['potentials_and_energies_above_hulls_per_atom_fullML'].append((round(-(h+1.91),2),E_above_hull))

# Save the batch of results into ESW_datas
# Note: Next step will be to merge all dictionaries in 'ESW_datas' into one final dictionary.
dumpfn(datas,os.path.join(current_directory,'ESW_datas',f'phase2-resume_ESW_datas_v7-{PD_nb}.json'))
