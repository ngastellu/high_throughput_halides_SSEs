# This script does a MLIP SP on the MP entries needed for the Phase Diagram

"""Stage 4 - MLIP single-point calculation of the Materials Project entries needed for the phase diagrams."""

ML_level = 'MACE-OMAT'
import time
from monty.serialization import dumpfn, loadfn
import os
from universal_model_loader import model_loader, calculator_loader
from logging_utils import get_logger
logger = get_logger(__file__)

model = model_loader(ML_level)
calculator = calculator_loader(relax=False,model=model)
main_directory = os.path.join('Test')
parent_directory = os.path.join(main_directory,'ML_PHASE_DIAGRAM_step4')
current_directory = os.path.join(parent_directory,'FULL_ML')
# Load the MP materials dict
MP_datas = loadfn(os.path.join(parent_directory,'Materials-all_materials_from_MP-for_PD.json'))

# Loop over the mp_ids
for mp_id in MP_datas['mp-id']:
    try:
        stt = MP_datas['mp-id'][mp_id]['structure']
    except KeyError:
        logger.warning(f"{mp_id} do not have any structure?")
        continue
    # MLIP SP
    start = time.time()
    energy, stt, nb_steps = calculator.calculate(structure=stt.copy())
    total_time = time.time() - start
    MP_datas['mp-id'][mp_id][f'{ML_level}_energy'] = energy
    MP_datas['mp-id'][mp_id][f'{ML_level}_SP_time_seconds'] = total_time
logger.info('Finished')


dumpfn(MP_datas,os.path.join(parent_directory,'Materials-all_materials_from_MP-for_PD.json'))




