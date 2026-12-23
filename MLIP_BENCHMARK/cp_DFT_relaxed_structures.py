#!/usr/bin/env python3

"""Collect the DFT-relaxed structures (CONTCAR.relax4) of the benchmark into structures.txt.gz and structure_names.txt."""

from pathlib import Path
from universal_structure_opener import structure_saver
from pymatgen.core.structure import Structure
from logging_utils import get_logger
logger = get_logger(__file__)



main_directory = Path('Test/')
dft_dir = main_directory / 'DFT/VASP-2RELAXp_2RELAXm_1SP'
save_dir = main_directory / 'ML_BENCHMARK/Starting_structures/DFT_relaxed_structures'
Path.mkdir(save_dir, parents=True, exist_ok=True)

all_stts = []
name_file = save_dir / 'structure_names.txt'
fo = open(name_file, 'w')


for run_dir in dft_dir.glob('mat_id*'):
    mat_id = run_dir.name
    contcar = run_dir / 'CONTCAR.relax4'
    logger.info('Reading %s', mat_id)
    try:
        stt = Structure.from_file(contcar)
    except Exception as e:
        logger.warning('%s: %s', mat_id, e)
        continue
    logger.info('%s: ok', mat_id)
    fo.write(mat_id + '\n')
    all_stts.append(stt)

save_file = str(save_dir / 'structures.txt')
structure_saver(save_file, all_stts)





