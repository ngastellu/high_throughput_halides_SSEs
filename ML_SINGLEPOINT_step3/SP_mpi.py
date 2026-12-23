# Pablo Roseiro: July 10, 2025
# Nicolas Gastellu: April 08, 2026 (added MPI parallelization)
# This script allows the batch SP of all structures from the 1 matl as identified by `job_id`, its index in `ordered_mat_by_nb_stts`
"""Stage 3 - MLIP single-point energies of all relaxed structures of ONE material, distributed over MPI ranks (job_id selects the material)."""

import time
import os
import numpy as np
from datetime import datetime
from mpi4py import MPI
##########################################################################
from universal_structure_opener import structure_opener
from universal_model_loader import model_loader, calculator_loader
from logging_utils import get_logger
logger = get_logger(__file__)
##########################################################################
def energy_saver(output_name=None,energy_datas=[],SPlevel=None):
    """
    Helper function to save the energy as .txt file.
    Inputs:
        output_name: str. Filename to write.
        energy_datas: list[float]. List of energies to save.
        SPlevel: str. Name of the MLIP used for SP.
    """
    # First save energies
    filename=output_name+'-energy.txt'
    with open(filename,'w') as f:
        f.write('File generated using '+SPlevel+' on '+ datetime.now().strftime("%d/%m/%Y %H:%M:%S")+'\n')
        for energy in energy_datas:
            f.write(str(float(energy))+'\n')
        f.write('File terminated on '+ datetime.now().strftime("%d/%m/%Y %H:%M:%S")+'\n')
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
##########################################################################
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nprocs = comm.Get_size()
##########################################################################
try:
    ML_level = str(os.environ['level'])
except KeyError:
    ML_level = 'MACE-OMAT'
    logger.warning('Default MACE-OMAT was used.')
job_id = int(os.environ['job_id'])
# Name of the MLIP used to relax the structures
stt_from_ML = 'MACE-OMAT'

main_directory = os.path.join('Test')
starting_stts_directory = os.path.join(main_directory,f'ML_RELAXATION_step2/{stt_from_ML}')
current_directory = os.path.join(main_directory,'ML_SINGLEPOINT_step3/')
saving_directory = os.path.join(current_directory,f'{ML_level}')
statistics_directory = os.path.join(current_directory,f'{ML_level}_stats')
##########################################################################
# Check if the saving directory exists and creates it. The try prevents two scripts to try to do the same thing, as they run in parallel
os.makedirs(saving_directory, exist_ok=True)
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
##########################################################################
# Load the model
model = model_loader(ML_level)
calculator = calculator_loader(relax=False,model=model)
##########################################################################

ordered_mat_by_nb_stts = np.load(os.path.join('Test', 'PREPARE_STRUCTURES_step1', 'Materials_ordered_by_nb_stts.npy'))
mat_idx = ordered_mat_by_nb_stts[job_id]

# Check if the file was already calculated (in case the code needs to be re-ran after a job/node crash)
if os.path.isfile(os.path.join(saving_directory,f'{ML_level}_{mat_idx}-energy.txt')):
    pass
else:
    overall_start_time = time.perf_counter()
    # Open all the relaxed structures of mat_idx
    all_mat_stts = structure_opener(
        filename=os.path.join(starting_stts_directory,f'{stt_from_ML}_{mat_idx}-structures-relaxed.txt.gz'),
        oxidation_dict=oxidation_dict,
        compressed=True)

    n_stts = len(all_mat_stts)
    proc_inds = distribute_stts(n_stts, nprocs, rank)
    mat_stts = [all_mat_stts[n] for n in proc_inds]

    # Prepare lists for times
    times = [False]*len(mat_stts)
    energies = [False]*len(mat_stts)
    # Loop over the X unrelaxed structures
    for ii in range(len(mat_stts)):
        stt = mat_stts[ii]
        # Time the relaxation
        start = time.perf_counter()
        energy, relaxed_stt, nb_steps = calculator.calculate(structure=stt.copy(), verbose=False)
        time_diff = time.perf_counter() - start
        # Save the relaxation statistics
        times[ii] = time_diff
        # Save the energy of each structure
        energies[ii] = energy

    local_results = list(zip(proc_inds, energies, times))

    logger.info(f'[{rank}] Done with SP loop! Calling gather.')
    all_results_nested = comm.gather(local_results, root=0)

    if rank == 0:
        all_times = np.zeros(len(all_mat_stts), dtype='float')
        all_energies = np.zeros(len(all_mat_stts), dtype='float')

        # Flatten nested list of results from each rank
        for rank_results in all_results_nested:
            for ee_tuple in rank_results: # <-- results for a single structure
                ii, rank_energy, rank_time = ee_tuple
                all_energies[ii] = rank_energy
                all_times[ii] = rank_time

        # Save all the energies (rank 0 only)
        energy_saver(output_name=os.path.join(saving_directory,f'{ML_level}_{mat_idx}'),
                        energy_datas=all_energies,
                        SPlevel=ML_level)
        overall_diff_time = time.perf_counter() - overall_start_time
        # Prints statistics of the job
        logger.info(f"{ML_level} took (seconds/#stts): mean:{np.mean(all_times)}, std:{np.std(all_times)}, min:{np.min(all_times)}, max:{np.max(all_times)}.")
        logger.info(f"Full job for mat #{mat_idx} took (seconds) {overall_diff_time} in total.")

        # Save the statistics data
        stats = {'mat_id':{mat_idx:{'all_times':all_times}}}
        np.save(os.path.join(statistics_directory,f'stats_for_mat_id-{mat_idx}'), stats)

exit()




