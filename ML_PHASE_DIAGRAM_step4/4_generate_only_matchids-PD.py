# Pablo: July 11, 2025
# This script
# The core of the script is to map each material to a []*15 list of 1 or 0. This allows to use a mask over the full matrix, to select only the elements that belong to the PhaseDiagram of interest.
# Returns:
#   perfect_match_datas_ids-for_PD.json: Exact index of 10100mats whose energy_above_hull will be extracted from one of the 2450 PhaseDiagram
#   indexes_MP_datas-for_PD_3501.json: Indexes of all elements (MP and 10100mats) that will be needed to construct of the 2450 PhaseDiagram
# Allows to create 2450 PhaseDiagrams needed for Phase2

# Note: Possible improvement: for the same MP entry (example: Li2, Li28), only use the lowest energy one.
# One could post-process the entries after their set-up.
# However, need to be wary if MLIP and DFT give different conclusions.

##########################################################################
from monty.serialization import dumpfn, loadfn
from itertools import combinations, product, chain
import numpy as np
import os
##########################################################################
metals = ['Ca','Y','Ti','Zr','Ta','Zn','Al','In','Si','Bi']
oxyhalides = ['F','Cl','Br','I','O']
all_elements = ['Li'] + metals + oxyhalides
def element_mapping(list_elements,mapping_reference,mapping_true_false=(1,0)):
    # Map each element to 1 if present and 0 if not
    tru,fal = mapping_true_false
    return [tru if el in list_elements else fal for el in mapping_reference]
##########################################################################
main_directory = os.path.join('/gpfs/groups/gc098/yx0194/Python/PhaseII_10100mats')
current_directory = os.path.join(main_directory,'ML_PHASE_DIAGRAM_step4')
ML_directory = os.path.join(current_directory,'FULL_ML')
##########################################################################
# Load 10100 materials entries
datas_entries = loadfn(os.path.join(current_directory,'entries-10100mats-ML_energies.json'))
# Load needed MP entries
mp_entries = loadfn(os.path.join(ML_directory,'entries-3501_mp-for_PD-ML_energies.json'))

# Map MP entries and the 10100 mats and save two matrices
mapped_mp_entries_compositions = np.array([element_mapping([str(i) for i in entry.elements],all_elements) for entry in mp_entries])
mapped_datas_entries_compositions = np.array([element_mapping([str(i.name) for i in entry.elements],all_elements) for entry in datas_entries])

# Generate all possible PhaseDiagrams from the list of metals and halides. Li should always be present!
# This generates a list of elements
all_types = []
for r_halide in range(1,3):
    for r_metal in range(1,4):
    
        metal_list = list(combinations(metals,r=r_metal))
        if r_halide == 1:
            halide_list = list(combinations(oxyhalides[:-1],r=r_halide))
        else:
            halide_list = list(combinations(oxyhalides,r=r_halide))
        mixed = list(product(metal_list,halide_list))
        new_mixed = [['Li']+list(chain(*combo)) for combo in mixed]
        all_types.extend(new_mixed)

# Map the 2450 obtained PhaseDiagram spaces: Gives a filter to find only matching phases.
# These elements will have their energy_above_hull calculated using this PhaseDiagram.
# Note: They can help construct other PhaseDiagrams (example: unary material), but this information is contained in indexes_MP_datas
mapped_all_types = np.array([element_mapping(one_type,all_elements,mapping_true_false=(1,0)) for one_type in all_types])
# Find each mat_id that belong to one of the 2450 PhaseDiagrams
# Example: perfect_match_datas_ids[0] = 0 (unary: Li-Ca-F), perfect_match_id[550] = [7822, 7842, 7862] (ternary: Li-In-Si-Ti-Br)
perfect_match_datas_ids = [[i for i,mapp in enumerate(mapped_datas_entries_compositions) if (mapp == mapped).all()] for mapped in mapped_all_types]
# Inverse mapping to get rid of all not part of subset: Gives a filter to find what is not part of the matching possibilities.
# Example: if inverse filter is (0, 1, 1, 0), anything that possess a component in (x, 1, 1, y) will be identified and removed.
# Example(suite): this allows to construct the phase diagram of (1, 0, 0, 1) containing all entries: (1, 0, 0, 1), (1, 0, 0, 0) and (0, 0, 0, 1).
invert_mapped_all_types = np.array([element_mapping(one_type,all_elements,mapping_true_false=(0,1)) for one_type in all_types])
# Save the MP indexes.
indexes_MP_datas = [(None,None)]*len(invert_mapped_all_types)
# Loop over the inverse filters
for mapped_id in range(len(invert_mapped_all_types)):
    mapped = invert_mapped_all_types[mapped_id]
    # Find indexes in MP materials where all elements of a MP mat belong to the wanted chemical space 
    indexes_MP = np.where(np.sum(mapped_mp_entries_compositions * mapped,axis=1) == 0)[0]
    # Find indexes in 10100 materials where all elements of a material belong to the wanted chemical space 
    indexes_datas = np.where(np.sum(mapped_datas_entries_compositions * mapped,axis=1) == 0)[0]
    if len(indexes_datas) == 0:
        # No need to calculate this PhaseDiagram
        indexes_MP_datas[mapped_id] = (None,None)
        continue
    # Save the pair indexes_MP and indexes_10100mats
    indexes_MP_datas[mapped_id] = (indexes_MP,indexes_datas)

# Exact index of 10100mats whose energy_above_hull will be extracted from one of the 2450 PhaseDiagram
dumpfn(perfect_match_datas_ids,os.path.join(current_directory,'perfect_match_datas_ids-for_PD.json'))
# Index of all elements (MP and 10100mats) that will be needed to construct of the 2450 PhaseDiagram
dumpfn(indexes_MP_datas,os.path.join(current_directory,f'indexes_MP_datas-for_PD_{len(mp_entries)}.json'))

