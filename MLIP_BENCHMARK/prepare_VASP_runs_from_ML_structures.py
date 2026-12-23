# Pablo Roseiro: July 30, 2025

"""Write the VASP run directories of the benchmark from MLIP-relaxed structures."""

import os
from json import load
from pymatgen.core.structure import Structure
from pymatgen.io.vasp.sets import MPStaticSet
from logging_utils import get_logger
logger = get_logger(__file__)


# Run labels
ML_levels = ['CHGNet',
            'CHGNet-MPtrj-PES-2.7M',
            'DeepMD-mptrj',
            'DeepMD-openlam',
            'M3GNet-PES',
            'MACE-MP',
            'MACE-OMAT',
            'MatterSim']

fmax = 0.05
maxsteps = 1000
optimizer = 'FIRE'
cpu_or_gpu = 'CPU'
batch_ids = range(20)
scaled = False

if scaled == True:
    STTfromWHERE = 'unrelaxed_structures-scaled'
else:
    STTfromWHERE = 'unrelaxed_structures'

# VASP settings
NELM = 300
NCORE = 6
SYMPREC = 1E-6
LREAL = 'False'

BENCH_DIR = os.path.join('Test','ML_BENCHMARK')
user_incar_settings={'NELM':NELM, 'NCORE':NCORE, 'SYMPREC':SYMPREC, 'ISYM':0, 'LREAL':LREAL}

for ML_level in ML_levels:
    logger.info(f'***** {ML_level} *****')
    for batch_id in batch_ids:
        logger.info('%s', batch_id)
        structures_dir = os.path.join(BENCH_DIR, "from_" + ML_level + "_" + str(cpu_or_gpu),f"relax-start_from_{STTfromWHERE}")
        structures_file = f"{ML_level}-batch_id-{batch_id}-{optimizer}-fmax{fmax}-maxsteps{maxsteps}.json"
        structures_path = os.path.join(structures_dir, structures_file)

        with open(structures_path, 'r') as fo:
            structures_dict = load(fo)

        for mat_id in structures_dict.keys():
            try:
                stt = Structure.from_dict(structures_dict[mat_id]['structure'])
            except Exception as e:
                logger.error(f'!!! ERROR: Missing structure for {mat_id}: {e} !!!')
                continue
            if scaled:
                dft_run_dir = f'{BENCH_DIR}/DFT_SP_benchmarks/{ML_level}-{optimizer}-fmax{fmax}-maxsteps{maxsteps}/{mat_id}'
            else:
                dft_run_dir = f'{BENCH_DIR}/DFT_SP_benchmarks/{ML_level}-{optimizer}-fmax{fmax}-maxsteps{maxsteps}/DFT_SP_on_unscaled_starting_structures/{mat_id}'
            os.makedirs(dft_run_dir, exist_ok=True)

            # Prepare the setter
            static = MPStaticSet(structure=stt,user_incar_settings=user_incar_settings)
            # Write INCAR, KPOINTS, POTCAR and POSCAR into the directory
            static.write_input(dft_run_dir)




