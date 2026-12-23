# Pablo Roseiro: July 21, 2025
# This scripts takes:
# - ref_stts: a list of unique structures that will serve as a reference
# - to_reduce_stts: a list of unique structures that will be compared with ref_stts
# If a structure from to_reduce_stts has a match using ModifiedStructureMatcher.fit() with one in ref_stts, it'll get removed.
# This scripts returns an updated version of to_reduce_stts containing only structures that didn't match with ref_stts.

# Note: both ref_stts and to_reduce_stts should contains a list of pre-reduced structures (= each should be unique).
##########################################################################
"""Stage 0 - remove from one set of unique structures those that already appear in a reference set (set_id compared with ref_id)."""

import os
import time
##########################################################################
from structure_matcher import ModifiedStructureMatcher
from universal_structure_opener import structure_opener,structure_saver
from logging_utils import get_logger
logger = get_logger(__file__)
##########################################################################
main_directory = os.path.join('Test/BLUEPRINTS_step0')
reference_directory = os.path.join(main_directory,'Third_batch','Parts')
sets_directory = os.path.join(main_directory,'Third_batch','Parts')
##########################################################################
# Batch size: default = 1000
try:
    batch_size = int(os.environ['batch_size'])
except (KeyError, ValueError):
    batch_size = 1000
# Read environment variables
bp_idx = int(os.environ['bp_id'])
# set_id: set to compare with the reference set
set_idx = int(os.environ['set_id'])
# ref_id: reference set of unique structures
ref_idx = int(os.environ['ref_id'])

# Loads the reference structures (uniques)
ref_stts = structure_opener(os.path.join(reference_directory,f'Base_{bp_idx}_set_{ref_idx}-structures.txt.gz'),
        compressed=True)
# Loads the list of structures to reduce compared to the reference
to_reduce_stt = structure_opener(os.path.join(sets_directory,f'Base_{bp_idx}_set_{set_idx}-structures.txt.gz'),
    compressed=True)

logger.info('Start reduction')
start_time = time.perf_counter()
# A list of all the unique structures from to_reduce_stt that do no belong to (did not match with stts from) ref_stts.
unmatched_stts = ModifiedStructureMatcher().remove_matching_structures(reference_list=ref_stts,to_reduce_list=to_reduce_stt, compare_only_list_together=True)

logger.info(f'Found {len(unmatched_stts)} uniques (not part of set #{ref_idx}) in set #{set_idx}. Took: {time.perf_counter() - start_time} seconds.')

structure_saver(filename=os.path.join(sets_directory,f'Base_{bp_idx}_set_{set_idx}-structures.txt'),all_stts=unmatched_stts,compressed=True)




