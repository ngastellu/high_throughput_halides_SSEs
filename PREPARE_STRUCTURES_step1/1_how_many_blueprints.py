# Pablo Roseiro: July 08, 2025
"""Stage 1 - assign the 10100 materials to their blueprint (bp_id) and write materials_with_BPid.json, with the species substitution of each material."""

from itertools import combinations
import numpy as np
from monty.serialization import dumpfn, loadfn
import os
from logging_utils import get_logger
logger = get_logger(__file__)
current_directory = os.path.join('Test','PREPARE_STRUCTURES_step1')
os.makedirs(current_directory, exist_ok=True)
# Import the list of blueprints ids ordered
blueprints_refs = loadfn(fn=os.path.join('Test','BLUEPRINTS_step0','combinations_blueprints.json'))

#############################################################################
# Prepare the keys for the substitutions
# 5 halides + O
halides_keys = ['F','Cl','Br','I','O']
# 10 metals
metals_keys = ['Ca','Y','Ti','Zr','Ta','Zn','Al','In','Si','Bi']
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
# Which proportions for the metal from M1 to M0.5 M'0.25 M"0.25
# x_met_list = [[1],
#               [0.5,0.25,0.25]]
# Which proportions for the halides from X6 to X5.75 X'0.25
# y_hal_list = [[6],
#          [5.75,0.25]]

#############################################################################
# List of the substitution dictionary of all the 10100 different materials
# By default, specie0 is for the cations or metals. sp_to_replace is always In.
# By default, specie1 is for the anions or oxyhalides. sp_to_replace is always Cl.
all_materials_dict = []
#############################################################################
### METAL dict
# List of the 505 different metal combinations
all_met_dict = []

# only need one metal
for met in combinations(metals_keys,r=1):
    met1 = met[0]
    dico = {"specie0": {"sp_to_replace": "In", "replacers": {met1:{'charge':metals[met1],'fraction':1}}}}
    all_met_dict.append(dico)

# need (A,B) metals
for met in combinations(metals_keys,r=2):
    met1, met2 = met
    dico = {"specie0": {"sp_to_replace": "In", "replacers": {met1:{'charge':metals[met1],'fraction':0.5},
                                                             met2:{'charge':metals[met2],'fraction':0.5}}}}
    all_met_dict.append(dico)

# need (A,B) and (B,A) metals
for met in combinations(metals_keys,r=2):
    met1, met2 = met
    dico = {"specie0": {"sp_to_replace": "In", "replacers": {met1:{'charge':metals[met1],'fraction':0.75},
                                                             met2:{'charge':metals[met2],'fraction':0.25}}}}
    all_met_dict.append(dico)
    dico = {"specie0": {"sp_to_replace": "In", "replacers": {met1:{'charge':metals[met1],'fraction':0.25},
                                                             met2:{'charge':metals[met2],'fraction':0.75}}}}
    all_met_dict.append(dico)

# need (A,B,C), (B,A,C), (C,A,B) metals
for met in combinations(metals_keys,r=3):
    met1, met2, met3 = met
    dico = {"specie0": {"sp_to_replace": "In", "replacers": {met1:{'charge':metals[met1],'fraction':0.5},
                                                             met2:{'charge':metals[met2],'fraction':0.25},
                                                             met3:{'charge':metals[met3],'fraction':0.25}}}}
    all_met_dict.append(dico)
    dico = {"specie0": {"sp_to_replace": "In", "replacers": {met1:{'charge':metals[met1],'fraction':0.25},
                                                             met2:{'charge':metals[met2],'fraction':0.5},
                                                             met3:{'charge':metals[met3],'fraction':0.25}}}}
    all_met_dict.append(dico)
    dico = {"specie0": {"sp_to_replace": "In", "replacers": {met1:{'charge':metals[met1],'fraction':0.25},
                                                             met2:{'charge':metals[met2],'fraction':0.25},
                                                             met3:{'charge':metals[met3],'fraction':0.5}}}}
    all_met_dict.append(dico)
#############################################################################
## HALIDE dict
# List of the 20 different oxyhalides combinations
all_hal_dict = []

# only need one halide
for hal in combinations(halides_keys,r=1):
    hal1 = hal[0]
    if hal1 == 'O':
        continue
    dico = {"specie1": {"sp_to_replace": "Cl", "replacers": {hal1:{'charge':halides[hal1],'fraction':6}}}}
    all_hal_dict.append(dico)

for hal in combinations(halides_keys,r=2):
    hal1, hal2 = hal
    if hal1 != 'O':
        dico = {"specie1": {"sp_to_replace": "Cl", "replacers": {hal1:{'charge':halides[hal1],'fraction':5.75},
                                                                hal2:{'charge':halides[hal2],'fraction':0.25}}}}
        all_hal_dict.append(dico)
    if hal2 != 'O':
        dico = {"specie1": {"sp_to_replace": "Cl", "replacers": {hal2:{'charge':halides[hal2],'fraction':5.75},
                                                                 hal1:{'charge':halides[hal1],'fraction':0.25},
                                                                    }}}
        all_hal_dict.append(dico)


# len(all_materials_dict) is the number of all combinations = of possible materials
for met_dict in all_met_dict:
    for hal_dict in all_hal_dict:
        # thanks to https://stackoverflow.com/questions/38987/how-do-i-merge-two-dictionaries-in-a-single-expression-in-python
        all_materials_dict.append(met_dict | hal_dict)

logger.info(f"A total of {len(all_materials_dict)} materials to generate!")
#############################################################################
def find_blueprint_id(blueprint,dico):
    """
    Author = Pablo Roseiro
    This function takes in a blueprint dictionary and a substitution dictionary. It iterates to find if the substitution dictionary is equivalent to the blueprint.
    It uses:
        a) number of cations and anions,
        b) fraction of cations and anions,
        c) overall charge of the system,
    to try to invalidate the equivalence.

    Inputs:
        blueprint: dict. Reference blueprint. 
        dico: dict. Substitution dictionary.
    Returns:
        bool.
    """
    cation_dic = dico['specie0']['replacers']
    cation_bp = blueprint['metal']
    cation_dic_fraction = [cation_dic[key]['fraction'] for key in cation_dic]
    cation_dic_charge = [cation_dic[key]['charge'] for key in cation_dic]
    anion_dic = dico['specie1']['replacers']
    anion_bp = blueprint['anion']
    anion_dic_fraction = [anion_dic[key]['fraction'] for key in anion_dic]
    anion_dic_charge = [anion_dic[key]['charge'] for key in anion_dic]

    charge_dic = sum([cation_dic_fraction[i]*cation_dic_charge[i] for i in range(len(cation_dic_fraction))] + \
                     [anion_dic_fraction[i]*anion_dic_charge[i] for i in range(len(anion_dic_fraction))])

    charge_bp = -blueprint['Li']

    # Check if same number of species
    if (len(cation_dic) != len(cation_bp['charge'])):
        return False
    if (len(anion_dic) != len(anion_bp['charge'])):
        return False
    # Check if fractions are the same
    if sorted(cation_dic_fraction) != sorted(cation_bp['fraction']):
        return False
    if sorted(anion_dic_fraction) != sorted(anion_bp['fraction']):
        return False
    # Check if overall charge is the same
    if np.round(charge_dic,4) != np.round(charge_bp,4):
        return False

    return True
#############################################################################
# Identify the blueprint of each material
all_materials_bp_id = []

for dico in all_materials_dict:
    bp_id = 0
    while not find_blueprint_id(blueprints_refs[bp_id],dico):
        bp_id +=1
    all_materials_bp_id.append(bp_id)

# Create a super dictionary containing mat_id, bp_id and the substitution dictionary
all_materials = []
for mat_id in range(len(all_materials_dict)):
    all_materials.append({'mat_id':mat_id,'bp_id':all_materials_bp_id[mat_id],'substitution_dict':all_materials_dict[mat_id]})
# Save the file
dumpfn(all_materials, fn=os.path.join(current_directory,'materials_with_BPid.json'), indent=1)




