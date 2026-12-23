# Pablo Roseiro: July 22, 2025
# This scripts takes a bp_id then merges all the set_idx (of 0 to batch_size stts) to make a final list of all uniques structures that make the blueprint.

##########################################################################
"""Stage 0 - merge all the sets (set_id) of one blueprint into the final list of unique structures, Blueprint_<bp_id>-structures.txt.gz."""

import os
import math
##########################################################################
from universal_structure_opener import structure_opener,structure_saver,structure_counter
from logging_utils import get_logger
logger = get_logger(__file__)
##########################################################################
main_directory = os.path.join('Test/BLUEPRINTS_step0')
non_reduced_directory = os.path.join(main_directory,'Second_batch')
sets_directory = os.path.join(main_directory,'Third_batch','Parts')
##########################################################################
# Batch size: default = 1000
try:
    batch_size = int(os.environ['batch_size'])
except (KeyError, ValueError):
    batch_size = 1000
# Read environment variables
bp_idx = int(os.environ['bp_id'])
try:
    max_s = int(os.environ['max_s'])
except (KeyError, ValueError):
    max_s = structure_counter(os.path.join(non_reduced_directory,f'Special_{bp_idx}-structures.txt.gz'))

logger.info('Start merging')
# Prepare a list for all the unique structures
all_stts = []
# Loop over all set_idx (the last set may contain fewer than batch_size structures, hence the ceiling)
for set_idx in range(math.ceil(max_s/batch_size)):
    # Open all stts of the set_idx. If empty, it is an empty list: []
    reduced_set_of_stts = structure_opener(os.path.join(sets_directory,f'Base_{bp_idx}_set_{set_idx}-structures.txt.gz'),
    compressed=True)
    # Extend the all_stts list with the set_idx's stts
    all_stts.extend(reduced_set_of_stts)

logger.info(f'A total of {len(all_stts)} uniques structures in bp_id={bp_idx}.')

os.makedirs(os.path.join(main_directory,'ALL_BLUEPRINTS'), exist_ok=True)
structure_saver(filename=os.path.join(main_directory,'ALL_BLUEPRINTS',f'Blueprint_{bp_idx}-structures.txt'),all_stts=all_stts,compressed=True)




