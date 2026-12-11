# Pablo: July 25, 2025
/!\ Warning, we noticed with Yasmine on July 25, 2025 that the previous algo used identified 3501 MP materials, but in reality, only 3471 MP material belong to the 2450 PhaseDiagrams (the new algo provides this number). This wasn't corrected, as these 25 wrong materials were not considered to construct the PhaseDiagrams. /!\

This folder calculate the energy_above_hull_per_atom of the 10100 materials of Phase2 by using the PhaseDiagram class of pymatgen.
0) Extract the need MP materials from a local copy of MP.
1) Construct the 10100 phase2 entries
2&3) MLIP SP on needed MP materials and construct the 3501 MP entries
4) Pre-process the indexes (MP and phase2 mats) needed to construct the 2450 PhaseDiagrams
5) Construct the 2450 PhaseDiagrams and calculate the energy_above_hull_per_atom of each 10100 phase2 material.

This directory contains:
.
|-- 0_MP_data_extract.py: Extract the MP materials that are needed for PhaseDiagrams from a local copy of MaterialsProject
|-- phase2-all_materials_from_MP-for_PD.json: 3501 MP materials that are needed to construct the 2450 PhaseDiagrams of Phase2.
|-- 1_construct_entries-10100mats.py: Constructs the entries of the 10100 materials by faking that the MLIP SP is a DFT-PBE calculation result. 
|-- entries-10100mats-ML_energies.json: 10100 entries of Phase2 (DeepMD-openlam energy).
|-- FULL_ML
|   |-- 2_SP_all_materials_from_MP.py: MLIP SP on the MP entries needed for the Phase Diagram 
|   |-- submit_py3-SP-all_materials_from_MP-step2.sh: submit MLIP SP (step2)
|   |-- 3_construct_entries_with_ML-MP.py: Constructs the MP entries needed for the PhaseDiagrams by faking that the MLIP SP is a DFT-PBE calculation result. 
|   |-- entries-3376_mp-ML_energies.json: 3376 MP entries (DeepMD-openlam energy).
|   `-- entries-3501_mp-ML_energies.json: 3501 MP entries (DeepMD-openlam energy). = MP entries + GNoME entries from MaterialsProject.
|-- 4_generate_only_matchids-PD.py: Map each material to a []*15 list of 1 or 0. This allows to use a mask over the full matrix, to select only the elements that belong to the PhaseDiagram of interest. Pre-processing of the 2450 PhaseDiagrams needed entries. 
|-- indexes_MP_datas-for_PD_3501.json: Exact index of 10100mats whose energy_above_hull will be extracted from one of the 2450 PhaseDiagram
|-- perfect_match_datas_ids-for_PD.json: Indexes of all elements (MP and 10100mats) that will be needed to construct of the 2450 PhaseDiagram
`-- 5_construct_PhaseDiagram.py: Loads pre-processed lists of indexes from MP and phase2 materials to construct 2450 PhaseDiagrams and extract only the energy_above_hull of the 10100 mats of Phase2. 



