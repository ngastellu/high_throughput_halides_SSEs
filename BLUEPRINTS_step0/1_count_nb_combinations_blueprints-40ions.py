# Pablo Roseiro: July 21, 2025
# This script loops over each bp_id and simply calculate the number of possible structures (unreduced).
# This prints the result to the slurm output.

##########################################################################
"""Stage 0 - count, for every bp_id, the number of possible (unreduced) structures of the 40-ion cell. The result is only logged."""

from pymatgen.core import Structure
from pymatgen.core.periodic_table import Specie
import os
##########################################################################
main_directory = os.path.join('Test/BLUEPRINTS_step0')
##########################################################################
ref_stt = Structure.from_file(os.path.join(main_directory,'reference_POSCAR'))
ref_stt = ref_stt.add_oxidation_state_by_element({'Li':1,'In':3,'Cl':-1})
##########################################################################
# Load the list of blueprints
from monty.serialization import loadfn
data_stts = loadfn(os.path.join(main_directory,"combinations_blueprints.json"))
##########################################################################
# The main algorithm to generate list of structures
from combinatorial_structures_preparation import StructuresSubstitutionPreparation
from logging_utils import get_logger
logger = get_logger(__file__)
##########################################################################
# Prepare the species for blueprints
Li = Specie('Li',1)
In = Specie('In',+3)
Cl = Specie('Cl',-1)
# Fake ions used to represent the dominant metal (Mg), second-dominating metal (Al) and less present metal (Ti).
metal_sub_list = ['Mg','Al','Ti']
# Fake ions used to represent the dominant halide (F), second-dominating anion (Br) [and less present anion, for example: (Cl)]
anion_sub_list = ['F','Br']

# Loop over each bp_id
for bp_idx in range(len(data_stts)):
    mat = data_stts[bp_idx]
    ##########################################################################
    # 1) Prepare substitution_dict in the correct format
    ##########################################################################
    logger.info(f"Going to prepare bp_id: {bp_idx}, dict: {mat}")
    substitution_dict = {"specie0": {"sp_to_replace": In,
                                      "replacers": {},
                         },
                         "specie1": {"sp_to_replace": Cl,
                                      "replacers": {},
                        }}
    r_fraction_metal = mat['metal']['fraction']
    r_fraction_anion = [i/6 for i in mat['anion']['fraction']]

    specie = 'specie0'
    for i in range(len(r_fraction_metal)):
        substitution_dict[specie]['replacers'][metal_sub_list[i]] = {}
        substitution_dict[specie]['replacers'][metal_sub_list[i]]['charge'] = mat['metal']['charge'][i]
        substitution_dict[specie]['replacers'][metal_sub_list[i]]['fraction'] = r_fraction_metal[i]
    specie = 'specie1'
    for i in range(len(r_fraction_anion)):
        substitution_dict[specie]['replacers'][anion_sub_list[i]] = {}
        substitution_dict[specie]['replacers'][anion_sub_list[i]]['charge'] = mat['anion']['charge'][i]
        substitution_dict[specie]['replacers'][anion_sub_list[i]]['fraction'] = r_fraction_anion[i]

    logger.info('sub_dict: %s', substitution_dict)
    ######### Copy structure object to decorate it with oxidation state
    stt = ref_stt.copy()

    ##########################################################################
    # 2) Run the code
    # Note: No need to provide a file_name, nothing will be saved, only printed to slurm output.
    ##########################################################################
    StructuresSubstitutionPreparation(substitution_dict,
            charge_balance_specie=Li,
            combination_nb=True,
            verbose=True,
                   ).apply_transformation(
                   stt.copy(),
                   )


exit()




