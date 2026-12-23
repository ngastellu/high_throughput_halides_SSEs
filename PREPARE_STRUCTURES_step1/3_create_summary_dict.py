# This script loads all generated structures and creates a resume dictionary file that will be updated throughout the workflow
"""Stage 1 - create Materials-summary.json (composition, bp_id and number of structures of each material), the file updated by later stages."""

from monty.serialization import dumpfn, loadfn
import os
from universal_structure_opener import structure_counter,partial_structure_opener

main_directory = os.path.join('Test')
structures_directory = os.path.join(main_directory,'Structures_from_blueprints')
refs = loadfn(fn=os.path.join(main_directory,'PREPARE_STRUCTURES_step1','materials_with_BPid.json'))
all_materials = {'mat_id':{}}
for i in refs:
    mat_id = i['mat_id']
    bp_id = i['bp_id']
    stt_path = os.path.join(structures_directory,f'Base_{mat_id}-structures.txt.gz')
    nb_stts = structure_counter(stt_path)
    stt_comp = str(partial_structure_opener(stt_path,start=0,end=1)[0].composition)
    all_materials['mat_id'][mat_id] = {'composition':stt_comp, 'bp_id':bp_id, 'stts':nb_stts}

dumpfn(all_materials, fn=os.path.join(main_directory,"Materials-summary.json"), indent=1)




