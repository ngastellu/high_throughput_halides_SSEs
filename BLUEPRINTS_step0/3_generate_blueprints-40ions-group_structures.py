# Pablo Roseiro: July 24, 2025
# Updated to re-order in decreasing fractions for metal and anions.

# Pablo Roseiro: July 21, 2025
# This script reads a bp_id from environment variables, then:
# 1) prepare it's substitution dict
# 2) determines what kind of substitution to apply
# 3) generate combinatorially all possible structures
# 4) use ModifiedStructureMatcher.group_structures() to remove equivalent structures
# 5) Saves a list of unique structures to a .txt.gz file.

##########################################################################
"""Stage 0 - generate all structures of one blueprint (bp_id read from the environment) and group the symmetry-equivalent ones in memory."""

from pymatgen.core import Structure
from pymatgen.core.periodic_table import Specie
import os
##########################################################################
main_directory = os.path.join('Test/BLUEPRINTS_step0')
saving_directory = os.path.join(main_directory,'ALL_BLUEPRINTS')
os.makedirs(saving_directory, exist_ok=True)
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

# Reads the bp_id from the environment variables
bp_idx = int(os.environ['bp_id'])
# Access the list id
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
# Re-order the metal fraction and charge in case they were unordered (from bigger fraction to smaller)
initial_fraction_sp0 = mat['metal']['fraction']
initial_charge_sp0 = mat['metal']['charge']
r_fraction_metal = [key for key,_ in sorted(zip(initial_fraction_sp0,initial_charge_sp0),reverse=True)]
r_charge_metal = [key for _,key in sorted(zip(initial_fraction_sp0,initial_charge_sp0),reverse=True)]
# Re-order the anion fraction and charge in case they were unordered (from bigger fraction to smaller)
initial_fraction_sp1 = mat['anion']['fraction']
initial_charge_sp1 = mat['anion']['charge']
r_fraction_anion = [key/6 for key,_ in sorted(zip(initial_fraction_sp1,initial_charge_sp1),reverse=True)]
r_charge_anion = [key for _,key in sorted(zip(initial_fraction_sp1,initial_charge_sp1),reverse=True)]

specie = 'specie0'
for i in range(len(r_fraction_metal)):
    substitution_dict[specie]['replacers'][metal_sub_list[i]] = {}
    substitution_dict[specie]['replacers'][metal_sub_list[i]]['charge'] = r_charge_metal[i]
    substitution_dict[specie]['replacers'][metal_sub_list[i]]['fraction'] = r_fraction_metal[i]
specie = 'specie1'
for i in range(len(r_fraction_anion)):
    substitution_dict[specie]['replacers'][anion_sub_list[i]] = {}
    substitution_dict[specie]['replacers'][anion_sub_list[i]]['charge'] = r_charge_anion[i]
    substitution_dict[specie]['replacers'][anion_sub_list[i]]['fraction'] = r_fraction_anion[i]

logger.info('sub_dict: %s', substitution_dict)
# Copy structure object to decorate it with oxidation state
stt = ref_stt.copy()

##########################################################################
# 2) Run the code
# Note: No need to provide an extension to file_name, this will automatically be either .txt or .txt.gz (compress=True, default).
##########################################################################
StructuresSubstitutionPreparation(substitution_dict,
        charge_balance_specie=Li,
        file_name=os.path.join(saving_directory,'Blueprint_'+str(bp_idx)),
        combination_nb=False,
        verbose=True,
        uniq_check=True,
               ).apply_transformation(
               stt.copy(),
               )


exit()




