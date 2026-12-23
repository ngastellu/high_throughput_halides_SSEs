# Pablo Roseiro: July 09, 2025
# Nicolas Gastellu: Mar 4, 2026
# This script relaxes, for each job (set_id = 0-296), 8 materials among the 2376 materials with the lowest number of structures
# (PART1): from 1 to 36 stts/material
# It relaxes 7 materials with a low number of structures, and 1 material with a high number of structures
"""Stage 2 - relax with an MLIP all structures of the materials that have the fewest structures (PART1); one job per set_id."""

import time
import os
import numpy as np
##########################################################################
from universal_structure_opener import structure_opener, structure_saver
from universal_model_loader import model_loader, calculator_loader
from logging_utils import get_logger
logger = get_logger(__file__)
##########################################################################

def get_dominant_halide(stt):
    symbols = [s.symbol for s in stt.species]
    halides = ['F', 'Cl', 'Br', 'I']
    halide_cts = {hal:symbols.count(hal) for hal in halides}
    return max(halide_cts, key=halide_cts.get)

def rescale_structure(stt, dominant_halide, volume_dict):
    dominant_halide = get_dominant_halide(stt)
    new_volume = volume_dict[dominant_halide]
    return stt.scale_lattice(new_volume)


try:
    ML_level = str(os.environ['level'])
except KeyError:
    ML_level = 'MACE-OMAT'
    logger.warning(f'Default {ML_level} was used.')

set_id = int(os.environ['set_id'])
main_directory = 'Test'
starting_stts_directory = os.path.join(main_directory, 'Structures_from_blueprints')
current_directory = os.path.join(main_directory,'ML_RELAXATION_step2')
saving_directory = os.path.join(current_directory,f'{ML_level}')
statistics_directory = os.path.join(current_directory,f'{ML_level}_stats')
##########################################################################
# Check if the saving directory exists and creates it. The try prevents two scripts to try to do the same thing, as they run in parallel
if not os.path.exists(saving_directory):
    try:
        os.makedirs(saving_directory)
    except OSError:
        pass
if not os.path.exists(statistics_directory):
    try:
        os.makedirs(statistics_directory)
    except OSError:
        pass
##########################################################################
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
volume_dict = {'F':486.0, 'Cl':888.0, 'Br':1067.0, 'I':1370.0}
##########################################################################
fmax, maxsteps = 0.05, 1000
# Load the model
model = model_loader(ML_level)
calculator = calculator_loader(relax=True,model=model,relaxer="FIRE")
##########################################################################

ordered_mat_by_nb_stts = np.load(os.path.join('Test', 'PREPARE_STRUCTURES_step1', 'Materials_ordered_by_nb_stts.npy'))

max_mat_id = 2376 #chosen to include to all mats w/ < 36 stts
nmats_per_job = 8
ordered_mat_by_nb_stts = ordered_mat_by_nb_stts[:max_mat_id]
chosen_idx = list(ordered_mat_by_nb_stts[set_id*nmats_per_job:(set_id+1)*nmats_per_job])
# Loop over the 8 mat_idx
for mat_idx in chosen_idx:
    overall_start_time = time.perf_counter()
    # Check if the file was already relaxed (in case the code needs to be re-ran after a job/node crash)
    if os.path.isfile(os.path.join(saving_directory,f'{ML_level}_{mat_idx}-structures-relaxed.txt.gz')):
        continue
    logger.info(f"Mat #{mat_idx}.")
    # Open all the unrelaxed structures of mat_idx
    mat_stts = structure_opener(
        filename=os.path.join(starting_stts_directory,f'Base_{mat_idx}-structures.txt.gz'),
        oxidation_dict=oxidation_dict,
        compressed=True)
    # Prepare lists for times and number of iterations
    all_times = [False]*len(mat_stts)
    all_iters = [False]*len(mat_stts)
    dom_hal = get_dominant_halide(mat_stts[0])
    # Loop over the X unrelaxed structures
    for ii in range(len(mat_stts)):
        stt = rescale_structure(mat_stts[ii], dom_hal, volume_dict)
        # Time the relaxation
        start = time.perf_counter()
        energy, relaxed_stt, nb_steps = calculator.calculate(structure=stt.copy(),fmax=fmax, steps=maxsteps, verbose=False)
        time_diff = time.perf_counter() - start
        # Save the relaxation statistics
        all_times[ii] = time_diff
        all_iters[ii] = nb_steps
        # Replace the unrelaxed structure by the relaxed one to save memory space
        mat_stts[ii] = relaxed_stt.copy()
    # Save all the relaxed structures to a compressed file
    structure_saver(filename=os.path.join(saving_directory,f'{ML_level}_{mat_idx}-structures-relaxed.txt'),
                    all_stts=mat_stts,
                    compressed=True)
    overall_diff_time = time.perf_counter() - overall_start_time
    # Prints statistics of the job
    logger.info(f"{ML_level} took (seconds/#stts): mean:{np.mean(all_times)}, std:{np.std(all_times)}, min:{np.min(all_times)}, max:{np.max(all_times)}.")
    logger.info(f"{ML_level} needed (iterations/#stts): mean:{np.mean(all_iters)}, std:{np.std(all_iters)}, min:{np.min(all_iters)}, max:{np.max(all_iters)}.")
    logger.info(f"Full job for mat #{mat_idx} took (seconds) {overall_diff_time} in total.")

    # Save the statistics data
    stats = {'mat_id':{mat_idx:{'all_times':all_times, 'all_iters':all_iters}}}
    np.save(os.path.join(statistics_directory,f'stats_for_mat_id-{mat_idx}'), stats)

exit()




