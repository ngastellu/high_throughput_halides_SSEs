# Pablo Roseiro: July 09, 2025
# Nicolas Gastellu: March 04, 2026 (added MPI parallelization)
# This script relaxes all the structures of ONE material, distributed over the MPI processes.
# The material is Materials_ordered_by_nb_stts.npy[job_id]. PART1 (1_structure-relax-fromML-CPU-PART1.py) covers
# indices 0-2375 (set_id = 0-296, 8 materials per job); this script must be run with job_id = 2376-10099.
"""Stage 2 - relax all the structures of ONE material, distributed over MPI ranks (job_id selects the material in Materials_ordered_by_nb_stts.npy)."""

import time
import os
import numpy as np
from mpi4py import MPI
##########################################################################
from universal_structure_opener import structure_opener, structure_saver
from universal_model_loader import model_loader, calculator_loader
from logging_utils import get_logger
logger = get_logger(__file__)
##########################################################################
def distribute_stts(n_stts, nprocs, rank):
    """Determines indices of structures that will be relaxed by process nb. `rank`. Tries to
    balance computational load evenly between all processes."""
    m = n_stts // nprocs
    r = n_stts % nprocs

    if r == 0:
        return np.arange(rank*m, (rank+1)*m, dtype='int')
    else: # If n_stts is not divisible by n_procs, add 1 extra stt to the load of the last r proc
        if rank < nprocs - r:
            return np.arange(rank*m, (rank+1)*m, dtype='int')
        else:
            k = rank - (nprocs - r)
            return np.arange(rank*m + k, (rank+1)*m + k + 1, dtype='int')
def get_dominant_halide(stt):
    symbols = [s.symbol for s in stt.species]
    halides = ['F', 'Cl', 'Br', 'I']
    halide_cts = {hal:symbols.count(hal) for hal in halides}
    return max(halide_cts, key=halide_cts.get)

def rescale_structure(stt, dominant_halide, volume_dict):
    dominant_halide = get_dominant_halide(stt)
    new_volume = volume_dict[dominant_halide]
    return stt.scale_lattice(new_volume)

##########################################################################
try:
    ML_level = str(os.environ['level'])
except (KeyError, ValueError):
    ML_level = 'MACE-OMAT'
    logger.warning(f'Default {ML_level} was used.')
job_id = int(os.environ['job_id'])
##########################################################################
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()
##########################################################################
main_directory = 'Test'
starting_stts_directory = os.path.join(main_directory, 'Structures_from_blueprints')
current_directory = os.path.join(main_directory,'ML_RELAXATION_step2')
saving_directory = os.path.join(current_directory,f'{ML_level}')
statistics_directory = os.path.join(current_directory,f'{ML_level}_stats')
os.makedirs(saving_directory, exist_ok=True)
os.makedirs(statistics_directory, exist_ok=True)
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

# Determine which materials to process from the job type
mat_idx = ordered_mat_by_nb_stts[job_id]

# Check if the file was already relaxed (in case the code needs to be re-ran after a job/node crash)
if os.path.isfile(os.path.join(saving_directory,f'{ML_level}_{mat_idx}-structures-relaxed.txt.gz')):
    pass
else:
    overall_start_time = time.perf_counter()
    logger.info(f"Mat #{mat_idx}.")
    # Open all the unrelaxed structures of mat_idx
    all_mat_stts = structure_opener(
        filename=os.path.join(starting_stts_directory,f'Base_{mat_idx}-structures.txt.gz'),
        oxidation_dict=oxidation_dict,
        compressed=True)

    n_stts = len(all_mat_stts)
    proc_inds = distribute_stts(n_stts, nprocs, rank)
    mat_stts = [all_mat_stts[n] for n in proc_inds]

    # Prepare lists for times and number of iterations
    times = np.zeros(len(mat_stts), dtype='float')
    iters = np.zeros(len(mat_stts), dtype='int')
    dom_hal = get_dominant_halide(all_mat_stts[0])
    # Loop over the X unrelaxed structures
    for ii in range(len(mat_stts)):
        stt = rescale_structure(mat_stts[ii], dom_hal, volume_dict)
        # Time the relaxation
        start = time.perf_counter()
        energy, relaxed_stt, nb_steps = calculator.calculate(structure=stt.copy(),fmax=fmax, steps=maxsteps, verbose=False)
        time_diff = time.perf_counter() - start
        # Save the relaxation statistics
        times[ii] = time_diff
        iters[ii] = nb_steps
        # Replace the unrelaxed structure by the relaxed one to save memory space
        mat_stts[ii] = relaxed_stt.copy()

    local_results = list(zip(proc_inds, mat_stts, times, iters))

    logger.info(f'[{rank}] Done with relaxations loop! Calling gather.')
    all_results_nested = comm.gather(local_results, root=0)

    if rank == 0:
        all_times = np.zeros(len(all_mat_stts), dtype='float')
        all_iters = np.zeros(len(all_mat_stts), dtype='int')

        # Flatten nested list of results from each rank
        for rank_results in all_results_nested:
            for stt_tuple in rank_results:
                ii, rank_stt, rank_time, rank_iters = stt_tuple
                all_mat_stts[ii] = rank_stt
                all_times[ii] = rank_time
                all_iters[ii] = rank_iters

        # Save all the relaxed structures to a compressed file
        structure_saver(filename=os.path.join(saving_directory,f'{ML_level}_{mat_idx}-structures-relaxed.txt'),
                        all_stts=all_mat_stts,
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




