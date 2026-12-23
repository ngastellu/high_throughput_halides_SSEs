#!/usr/bin/env python3

"""Remove the Materials Project 2020 compatibility corrections from the CHGNet benchmark energies."""

import shutil
from pathlib import Path
import json
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry
from benchmark_run import BenchmarkRun
from logging_utils import get_logger
logger = get_logger(__file__)

BENCHMARK_DIR = Path('Test/ML_BENCHMARK/')
OPTIMIZER = 'FIRE'
FMAX = 0.05
MAXSTEPS = 1000
CPU_OR_GPU = 'CPU'
NBATCHES = 20
MODEL_LIST = ['VASP_PBE',
            'CHGNet',
            'CHGNet-MPtrj-PES-2.7M',
            'DeepMD-mptrj',
            'DeepMD-openlam',
            'M3GNet-PES',
            'MACE-MP',
            'MACE-OMAT',
            'MatterSim']

oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals

##########################################################################
def append_parameters(my_entry):
    potcar_symbols = {
            'Li':'PAW_PBE Li_sv 10Sep2004',
            'In':'PAW_PBE In_d 06Sep2000',
            'Cl':'PAW_PBE Cl 06Sep2000',
            'F':'PAW_PBE F 08Apr2002',
            'Br':'PAW_PBE Br 06Sep2000',
            'I':'PAW_PBE I 08Apr2002',
            'O':'PAW_PBE O 08Apr2002',
            'Ca':'PAW_PBE Ca_sv 06Sep2000',
            'Y':'PAW_PBE Y_sv 25May2007',
            'Ti':'PAW_PBE Ti_pv 07Sep2000',
            'Zr':'PAW_PBE Zr_sv 04Jan2005',
            'Ta':'PAW_PBE Ta_pv 07Sep2000',
            'Zn':'PAW_PBE Zn 06Sep2000',
            'Al':'PAW_PBE Al 04Jan2001',
            'Si':'PAW_PBE Si 05Jan2001',
            'Bi':'PAW_PBE Bi 08Apr2002',
            }
    els = [i.name for i in my_entry.structure.elements]
    my_entry.parameters['run_type'] = 'GGA'
    my_entry.parameters['potcar_symbols'] = [potcar_symbols[el] for el in els]
    return my_entry

def update_json(benchmark_run, scaled_starting_structures=True):

    CHGNet_model = benchmark_run.model_SP

    if benchmark_run.model_relax == 'VASP_PBE':
        workdir = BENCHMARK_DIR / f'from_DFT_relaxed_structures_{CPU_OR_GPU}' / f'SP_by_{CHGNet_model}_{CPU_OR_GPU}'
    else:
        if scaled == True:
            workdir = BENCHMARK_DIR / f'from_{benchmark_run.model_relax}_{CPU_OR_GPU}' / f'SP_by_{CHGNet_model}_{CPU_OR_GPU}'
        else:
            workdir = BENCHMARK_DIR / f'from_{benchmark_run.model_relax}_{CPU_OR_GPU}' / 'SP_on_unscaled_starting_structures' / f'SP_by_{CHGNet_model}_{CPU_OR_GPU}'

    for datfile in workdir.glob('CHGNet*json'):
        shutil.copy(datfile, workdir / f'old_{datfile.name}')

        with open(datfile) as fo:
            data = json.load(fo)

        for stt_id in data.keys():
            energy = data[stt_id][f"{CHGNet_model}_energy"]
            stt = benchmark_run.structures[stt_id]
            my_entry = ComputedStructureEntry(stt,energy)
            my_entry.data['oxidation_states'] = oxidation_dict
            my_entry = append_parameters(my_entry)
            Processed_entry = MaterialsProject2020Compatibility('GGA',
                    check_potcar_hash=False
                    ).process_entry(my_entry)
            data[stt_id][f"{CHGNet_model}_energy-withoutMPcorr"] = energy - Processed_entry.correction
        with open(datfile, 'w') as fo:
            json.dump(data, fo)


##########################################################################

CHGNet_models = ["CHGNet","CHGNet-MPtrj-PES-2.7M"]
scaled=True

for model_relax in MODEL_LIST:
    logger.info(f'\n{model_relax}: ')
    for CHGNet_model in CHGNet_models:
        logger.info('%s', CHGNet_model)
        benchmark_run = BenchmarkRun(model_relax, CHGNet_model, load_structures=True,scaled_starting_structures=scaled)
        update_json(benchmark_run, scaled_starting_structures=scaled)




