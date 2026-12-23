# Pablo Roseiro: July 21, 2025
# This script reads a bp_id from environment variables, then:
# 1) prepare it's substitution dict
# 2) determines what kind of substitution to apply
# 3) generate combinatorially all possible structures
# 4) Saves a list of non unique structures to a .txt.gz file.

# Note: This script is used for bp_id having a number of possible structures > 30,000

##########################################################################
"""Stage 0 - generate all structures of one blueprint (bp_id from the environment) and write them on the fly, without grouping, for blueprints that are too large for step 3."""

from pymatgen.core import Structure
from pymatgen.core.periodic_table import Specie
import os
##########################################################################
main_directory = os.path.join('Test/BLUEPRINTS_step0')
saving_directory = os.path.join(main_directory,'Second_batch')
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
# Note: This is the "write on-the-fly" version
from combinatorial_structures_preparation_write_on_the_fly import StructuresSubstitutionPreparation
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
# Copy structure object to decorate it with oxidation state
stt = ref_stt.copy()
##########################################################################
# 2) Run the code
# Note: No need to provide an extension to file_name, this will automatically be either .txt or .txt.gz (compress=True, default).
##########################################################################
StructuresSubstitutionPreparation(substitution_dict,
        charge_balance_specie=Li,
        file_name=os.path.join(saving_directory,'Special_'+str(bp_idx)),
        combination_nb=False,
        verbose=True,
                ).apply_transformation(
                stt.copy(),
                )


exit()




