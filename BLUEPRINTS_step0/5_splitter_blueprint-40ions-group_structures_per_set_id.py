# Pablo Roseiro: July 21, 2025
# This scripts takes slices of batch_size from bp_ids that have a huge number of structures then use ModifiedStructureMatcher.group_structures() to reduce the list of 1000 structures to X unique structures.
# This is the first step of the blueprint advanced generation workflow. Second step is to iterate and remove all equivalent structures from the batches with regard to each others.

##########################################################################
"""Stage 0 - for very large blueprints, take one slice (set_id) of batch_size structures and reduce it to its unique structures with ModifiedStructureMatcher.group_structures()."""

import os
import time
##########################################################################
from structure_matcher import ModifiedStructureMatcher
from universal_structure_opener import structure_counter,structure_saver,partial_structure_opener
from logging_utils import get_logger
logger = get_logger(__file__)
##########################################################################
main_directory = os.path.join('Test/BLUEPRINTS_step0')
sets_directory = os.path.join(main_directory,'Second_batch')
saving_directory = os.path.join(main_directory,'Third_batch','Parts')
os.makedirs(saving_directory, exist_ok=True)
##########################################################################
# Batch size: default = 1000
try:
    batch_size = int(os.environ['batch_size'])
except OSError:
    batch_size = 1000
# Read environment variables
bp_idx = int(os.environ['bp_id'])
# set_id
set_idx = int(os.environ['set_id'])
# Total number of equivalent/non-reduced structures
try:
    max_s = int(os.environ['max_s'])
except (KeyError, ValueError):
    max_s = structure_counter(os.path.join(sets_directory,f'Special_{bp_idx}-structures.txt.gz'))

# Make a slice of size batch_size
start = set_idx * batch_size
end = (set_idx + 1) * batch_size
# Auto-correct if end goes beyond max number of structures
if end > max_s:
    end = max_s
# Loads a slice of structures
all_stts = partial_structure_opener(os.path.join(sets_directory,f'Special_{bp_idx}-structures.txt.gz'),
        start=start,
        end=end,
        compressed=True)
logger.info(f'Start set #{set_idx} with {len(all_stts)} non-reduced structures.')
start_time = time.perf_counter()

# Reduces the list to only unique structures
all_stts = [equiv_stts[0].copy() for equiv_stts in ModifiedStructureMatcher().group_structures(all_stts)]
logger.info(f'Found {len(all_stts)} in set #{set_idx}. Took: {time.perf_counter() - start_time} seconds.')

# Save the new list of structures to a sub-id
structure_saver(filename=os.path.join(saving_directory,f'Base_{bp_idx}_set_{set_idx}-structures.txt'),all_stts=all_stts,compressed=True)


exit()




