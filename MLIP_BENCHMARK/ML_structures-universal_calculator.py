# Pablo Roseiro: July 18, 2025
# This file is a general script to do relaxation or single point with MLIPs on any structure (should exist in Starting_structures/), with different ase optimization algorithm and fmax, maxsteps criteria.
# It was made for the benchmark of = 1000 structures = 500 materials * 2 stts.
# It is designed to be ran 20 times in parrallel thanks to job arrays (slurm).
# Note: To use it in a non-batch way, remove the slicing of `mat_stts` and `structures_order` by `batch_id` (50 structures per batch) in the `"_structures" in STTfromWHERE` branch.

##########################################################################
"""Relax or compute single points of the benchmark structures with a chosen MLIP, in batches; configured through environment variables (level, relax, scaled, BATCH_ID, FMAX, MAXSTEPS, OPTIMIZER, ...)."""

import os
import json
##########################################################################
from pymatgen.core import Structure
from universal_structure_opener import universal_structure_opener
import time
import numpy as np
from monty.serialization import dumpfn
from logging_utils import get_logger
logger = get_logger(__file__)
BENCH_DIR = os.path.join('Test','ML_BENCHMARK')
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
##########################################################################
try:
    fmax = float(os.environ['FMAX'])
    maxsteps = int(os.environ['MAXSTEPS'])
except (KeyError, ValueError):
    fmax = 0.05
    maxsteps = 1000
    logger.warning(f'Used default: fmax={fmax}, maxsteps={maxsteps}')

batch_id = int(os.environ['BATCH_ID'])

# Recover script parameters from the env variables
cpu_or_gpu = os.environ['cpu_or_gpu']
ML_level = os.environ['level']
STTfromWHERE = os.environ['STTfromWHERE']
try:
    optimizer = os.environ['OPTIMIZER']
except KeyError:
    optimizer = 'FIRE'

relax = False
try:
    start_relax_if_SP = os.environ['START_RELAX_IF_SP']
    if start_relax_if_SP != '':
        start_relax_if_SP = 'start_from_'+os.environ['START_RELAX_IF_SP']+'-'
except KeyError:
    start_relax_if_SP = ''
try:
    scaled = (os.environ['scaled'] == 'True')
except Exception as e:
    logger.error('[ML_structures-universal_calculator.py] ERROR reading `scaled` environment variable:  %s', e)
    logger.warning('Setting `scaled` to False in script.')
    scaled = False
if os.environ['relax'] == 'True':
    relax = True
    start_relax_if_SP = ''
##########################################################################
if ML_level in ['M3GNet-PES','CHGNet-MPtrj-PES-2.7M','MACE-MP','MACE-OMAT','CHGNet','MatterSim','DeepMD-openlam','DeepMD-mptrj']:
    from universal_model_loader import model_loader, calculator_loader
    # Load the model
    model = model_loader(ML_level)
    calculator = calculator_loader(relax,model,relaxer=optimizer)
##########################################################################

### Load all 1000 structures
if "_structures" in STTfromWHERE:
    mat_stts = universal_structure_opener(
        filename=os.path.join(BENCH_DIR, "Starting_structures/"+STTfromWHERE, "structures.txt.gz"),
        oxidation_dict=oxidation_dict,
        compressed=True
    )
    start_relax_if_SP = ''
    with open(os.path.join(BENCH_DIR, "Starting_structures",STTfromWHERE,"structure_names.txt"), 'r') as f:
        structures_order = f.read().splitlines()
    mat_stts = mat_stts[50*batch_id:50*(batch_id+1)]
    structures_order = structures_order[50*batch_id:50*(batch_id+1)]

else:
    if scaled == True:
        filename=os.path.join(BENCH_DIR, f"from_{STTfromWHERE}_{cpu_or_gpu}/relax-start_from_unrelaxed_structures-scaled/{STTfromWHERE}-batch_id-{batch_id}-{optimizer}-fmax{fmax}-maxsteps{maxsteps}.json")
    else:
        filename=os.path.join(BENCH_DIR, f"from_{STTfromWHERE}_{cpu_or_gpu}/relax-start_from_unrelaxed_structures/{STTfromWHERE}-batch_id-{batch_id}-{optimizer}-fmax{fmax}-maxsteps{maxsteps}.json")
    with open(filename) as fo:
        structures_data = json.load(fo)
    structures_order = list(structures_data.keys())
    mat_stts = []
    for stt_id in structures_order:
        try:
            mat_stts.append(Structure.from_dict(structures_data[stt_id]['structure']))
        except (KeyError, TypeError, ValueError):
            logger.warning(f'[ML_structures-universal_calculator.py] Missing structure for {stt_id}.')

##########################################################################



data = {}

### use the ML models

nsuccess = 0
for i in range(len(mat_stts)):
    stt = mat_stts[i].copy()
    structure_id = structures_order[i]
    if relax:
        logger.info(f"Start relax of {structure_id}")
    data[structure_id] = {}
    try:
        start = time.perf_counter()
        energy, relaxed_stt, nb_steps = calculator.calculate(structure=stt,fmax=fmax, steps=maxsteps)
        end_time = time.perf_counter() - start
        if relax:
            data[structure_id] = {'structure':relaxed_stt.copy(), 'nb_relax_steps': nb_steps, 'time_seconds': end_time}
        data[structure_id][f'{ML_level}_energy'] = float(energy)
        if not relax:
            data[structure_id]['SP_time_seconds'] = end_time
        logger.info(f"{structure_id} took: {np.round(end_time,3)} seconds, for {nb_steps} steps.")
        nsuccess += 1
    except Exception as e:
        logger.warning('%s', e)
        continue

logger.info(f'Finished batch {batch_id}!\n{nsuccess} / {len(mat_stts)} successful calculations.')

# Save the results to disk
if relax:
    # Save the results in a new folder indicating the name of the model used for the relaxation
    output_dir = os.path.join(BENCH_DIR, "from_" + ML_level + "_" + str(cpu_or_gpu),f"relax-start_from_{STTfromWHERE}")
else:
    # Save the results in a new subfolder of the folder where the data was
    if scaled == True:
        output_dir = os.path.join(BENCH_DIR, "from_"+STTfromWHERE+"_"+str(cpu_or_gpu), "SP_by_"+ML_level + "_" + str(cpu_or_gpu))
    else:
        output_dir = os.path.join(BENCH_DIR, "from_"+STTfromWHERE+"_"+str(cpu_or_gpu), "SP_on_unscaled_starting_structures","SP_by_"+ML_level + "_" + str(cpu_or_gpu))

os.makedirs(output_dir, exist_ok=True)

outfile = os.path.join(output_dir,f"{ML_level}-batch_id-{batch_id}-{start_relax_if_SP}{optimizer}-fmax{fmax}-maxsteps{maxsteps}.json")
logger.info(f"Saving results to json {outfile}...")
dumpfn(data, outfile)

logger.info("Finished!")




