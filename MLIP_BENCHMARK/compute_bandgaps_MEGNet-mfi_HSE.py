# Nicolas Gastellu: December 10, 2025
# This script predicts the HSE bandgap of materials using MEGNet-mfi_HSE

##########################################################################
"""Predict the HSE bandgaps of the benchmark structures with MEGNet-mfi_HSE for a given relaxation model."""

from time import perf_counter
import sys
from pathlib import Path
import json
import torch
import matgl
from utils_benchmark import get_relaxed_structures



MODEL_LIST = ['VASP_PBE',
            'CHGNet',
            'CHGNet-MPtrj-PES-2.7M',
            'DeepMD-mptrj',
            'DeepMD-openlam',
            'M3GNet-PES',
            'MACE-MP',
            'MACE-OMAT',
            'MatterSim']

OPTIMIZER = 'FIRE'
FMAX = 0.05
MAXSTEPS = 1000
CPU_OR_GPU = 'CPU'

relax_model = sys.argv[1]
if relax_model not in MODEL_LIST:
    raise ValueError(f"{relax_model} is not a valid relax_model value. It must be one of the following:\n{','.join(MODEL_LIST)}")

##########################################################################

# Use the HSE prediction of MEGNet-mfi
model = matgl.load_model("MEGNet-MP-2019.4.1-BandGap-mfi")
graph_idx, method = (2, "HSE")
graph_attrs = torch.tensor([graph_idx])

##########################################################################
oxidation_dict = {'Li':1,'In':3,'Cl':-1}
halides = {'F':-1,'Cl':-1,'Br':-1,'I':-1,'O':-2}
metals = {'Ca':2,'Y':3,'Ti':4,'Zr':4,'Ta':5,'Zn':2,'Al':3,'In':3,'Si':4,'Bi':3}
oxidation_dict = oxidation_dict | halides | metals
##########################################################################
main_directory = Path('Test/ML_BENCHMARK')
current_directory = main_directory / 'bandgap_test'


stts_dict = get_relaxed_structures(relax_model)
bg_dict = {}
times_dict = {}

for stt_id, stt in stts_dict.items():
    # Predict bandgap
    start = perf_counter()
    bandgap = float(model.predict_structure(structure=stt, state_attr=graph_attrs))
    end = perf_counter()
    # Save it
    bg_dict[stt_id] = bandgap
    times_dict[stt_id] = end - start

# Save results
if relax_model == 'VASP_PBE':
    out_dir = main_directory / f'from_DFT_relaxed_structures_{CPU_OR_GPU}'
else:
    out_dir = main_directory / f'from_{relax_model}_{CPU_OR_GPU}'

out_dir.mkdir(parents=True, exist_ok=True)
out_file_bg = out_dir / f'MEGNet_bandgaps_{OPTIMIZER}_fmax{FMAX}_maxsteps{MAXSTEPS}_{CPU_OR_GPU}.json'
json.dump(bg_dict, out_file_bg.open('w'))

out_file_times = out_dir / f'MEGNet_bg_times_{OPTIMIZER}_fmax{FMAX}_maxsteps{MAXSTEPS}_{CPU_OR_GPU}.json'
json.dump(times_dict, out_file_times.open('w'))




