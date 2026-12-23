# This scripts creates the (unscaled) structures of each material from its blueprint. Volume rescaling is done at relaxation time (ML_RELAXATION_step2).
"""Stage 1 - create the (unscaled) structures of every material that shares a blueprint (bp_id from the environment)."""

from monty.serialization import loadfn
from universal_structure_opener import structure_opener,structure_saver
import os
from logging_utils import get_logger
logger = get_logger(__file__)
#############################################################################
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
# These species (Mg, Al, Ti, F, Br) are used as dummy ions in the blueprints substitution dict
# Mg is the first cation specie (highest fraction), Al is the second cation specie (second highest fraction), Ti is the third cation specie (lowest fraction), if applicable
bp_metals = ['Mg','Al','Ti']
# F is the first anion specie (highest fraction), Br is the second anion specie (lowest fraction), if applicable
bp_halides = ['F','Br']
#############################################################################
main_directory = os.path.join('Test')
saving_directory = os.path.join(main_directory,'Structures_from_blueprints')
blueprint_directory = os.path.join('Test','BLUEPRINTS_step0','ALL_BLUEPRINTS')
os.makedirs(saving_directory, exist_ok=True)
#############################################################################
# This is a list of {'mat_id':int,
#                                                    'replacers':{$element:{'charge':int, 'fraction':float}}}}}
data = loadfn(os.path.join('Test','PREPARE_STRUCTURES_step1','materials_with_BPid.json'))
blueprints_refs = loadfn(os.path.join('Test','BLUEPRINTS_step0','combinations_blueprints.json'))
#############################################################################
# This script is designed to be general for all blueprints ids
bp_id = int(os.environ['bp_id'])


# Extract all mat_ids that share the same blueprint bp_id
bp_ordered_data = {'bp_id':{bp_id:[]}}
for mat in data:
    if mat['bp_id'] == bp_id:
        bp_ordered_data['bp_id'][bp_id].append(mat)

# Open the blueprint list of structures
bp = bp_id
bp_stts = structure_opener(os.path.join(blueprint_directory,f'Blueprint_{bp}-structures.txt.gz'))
logger.info('Blueprint loaded')
# Prepare the blueprint informations
blueprint = blueprints_refs[bp]
cation_bp = blueprint['metal']
anion_bp = blueprint['anion']
#############################################################################
# Loop over X mat_ids that share the same blueprint bp_id
for mat_dict in bp_ordered_data['bp_id'][bp]:
    mat_id = mat_dict['mat_id']
    sub_dict = mat_dict['substitution_dict']
    # Make a copy of the blueprint structures
    mat_stts = [stt.copy() for stt in bp_stts]
    # Cation
    cation_dic = sub_dict['specie0']['replacers']
    cation_dic_fraction = [cation_dic[key]['fraction'] for key in cation_dic]
    # https://stackoverflow.com/questions/6618515/sorting-list-according-to-corresponding-values-from-a-parallel-list
    # Sort the cation fractions and species by increasing fraction
    sorted_cation_dic = [key for _, key in sorted(zip(cation_dic_fraction,cation_dic),reverse=True)]
    # Anion
    anion_dic = sub_dict['specie1']['replacers']
    anion_dic_fraction = [anion_dic[key]['fraction'] for key in anion_dic]
    # Sort the anion fractions and species by increasing fraction
    sorted_anion_dic = [key for _, key in sorted(zip(anion_dic_fraction,anion_dic),reverse=True)]
    # Create a mapping of blueprint cation -> material cation, blueprint abuib -> material anion, then merge them
    replace_dict = {bp_metals[i]:sorted_cation_dic[i] for i in range(len(sorted_cation_dic))} | {bp_halides[i]:sorted_anion_dic[i] for i in range(len(sorted_anion_dic))}
    # Prepare the oxidation states dictionary
    oxidation_states = {'Li':1} | {cation:metals[cation] for cation in sorted_cation_dic} | {anion:halides[anion] for anion in sorted_anion_dic}
    # Replace species then sort the structure
    for mat_i in range(len(mat_stts)):
        stt = mat_stts[mat_i]
        stt.replace_species(replace_dict)
        stt.add_oxidation_state_by_element(oxidation_states)
        stt.sort()
        mat_stts[mat_i] = stt.copy()
    # Save the new list of structures
    structure_saver(os.path.join(saving_directory,f'Base_{mat_id}-structures.txt'),mat_stts)




