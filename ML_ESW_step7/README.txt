# Pablo: July 15, 2025

This folder calculates the Electrochemical Stability Window of the 10100 materials of Phase2 by constructing X GrandPotentialPhaseDiagram over a range of different Li metal potential.
0') Take the 10100 entries from ML_PHASE_DIAGRAM_step4/
1') Take the indexes (MP and phase2 mats) needed to construct the 2450 GrandPotentialPhaseDiagrams
2) Construct 601 times the 2450 GrandPotentialPhaseDiagrams over a range of Li metal potential
3) Extract the electrochemical stability window of each 10100 phase2 material.

Note: Initial Phase2 used DeePMD-openlam energies, over CHGNet relaxed structures.

This directory contains:
.
|-- 1_batch_construct_GrandPotentialPhaseDiagram-fullML.py: Batch constructs 601 * GrandPotentialPhaseDiagram (varying Li metal potential from 0V to -6V) and save batch result into ESW_datas/
|-- job_array_py3-std-batch_construct_GPPD-ESW-step1.sh: Job array submit 245 batches of 1_batch...py
|-- ESW_datas: Temporary datas of the batches
|-- 2_merge_ESW_datas.py: Merge the 245 datas of the batches into phase2-resume_ESW_datas_v7.json
|-- phase2-resume_ESW_datas_v7.json: ESW raw datas [(potential,energy_above_hull_at_potential)] of 10100 materials.
`-- 3_extract_ESW.py: Post-process the results to extract the stability window of the materials and update phase2-resume_v7.json.

