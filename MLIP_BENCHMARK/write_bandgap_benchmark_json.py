#!/usr/bin/env python3

"""Write the DFT and MEGNet bandgap and timing summaries of the benchmark to JSON."""

import json
from pathlib import Path
import numpy as np
from utils_benchmark import get_DFT_bandgaps, get_DFT_bandgap_times
from pymatgen.core.structure import Structure
from logging_utils import get_logger
logger = get_logger(__file__)


def write_dft_bg_json(bg_file):
    """Writes JSON file containing the bandgaps computed by a SINGLE method (i.e., DFT or MEGnet)."""
    logger.info('Extracting DFT bandgaps...')
    bandgaps_dict = get_DFT_bandgaps()
    logger.info('Done!')

    logger.info(f'Saving results to {bg_file}...')
    json.dump(bandgaps_dict, open(bg_file, 'w'))
    logger.info('Done! Returning dictionary.')

    return bandgaps_dict


def write_summary_json(out_file, dft_bg, ml_bg, dft_times, ml_times, compositions):
    """Writes JSON summarising bandgap benchmark test."""
    dft_keys = set(dft_bg.keys())
    ml_keys = set(ml_bg.keys())
    compositions_keys = set(compositions.keys())
    common_keys = dft_keys & ml_keys & compositions_keys
    logger.info(f'# of keys common to DFT dict, ML dict, and compositions dict (should be 1000) = {len(common_keys)}')

    summary_dict = {}
    for stt_id in common_keys:
        try:
            bg_dft = dft_bg[stt_id]
            bg_ml = ml_bg[stt_id]
            time_dft = dft_times[stt_id]
            time_ml = ml_times[stt_id]
            comp = compositions[stt_id]
            diff = abs(bg_dft - bg_ml)
            summary_dict[stt_id] = {'bg_DFT': bg_dft,
                                    'bg_MEGNet': bg_ml,
                                    'abs_diff_bg': diff,
                                    'time_DFT': time_dft,
                                    'time_MEGNet': time_ml,
                                    'composition': comp}
        except Exception as e:
            logger.error('%s %s', f'ERROR with {stt_id}: ', e)


    logger.info(f'Dumping summary dict to {out_file}...')
    json.dump(summary_dict, open(out_file, 'w'))
    logger.info('Done! Returning summary dict.')
    return summary_dict

##########################################################################################

DFT_DIR = Path('Test/DFT/')
BENCHMARK_DIR = Path('Test/ML_BENCHMARK/')
OPTIMIZER = 'FIRE'
FMAX = 0.05
MAXSTEPS = 1000
CPU_OR_GPU = 'CPU'

dft_bg_file = BENCHMARK_DIR / 'DFT_bandgaps.json'
ml_bg_file = BENCHMARK_DIR / f'from_DFT_relaxed_structures_{CPU_OR_GPU}' / f'MEGNet_bandgaps_{OPTIMIZER}_fmax{FMAX}_maxsteps{MAXSTEPS}_{CPU_OR_GPU}.json'

dft_timings_file = BENCHMARK_DIR / 'DFT_bandgap_times.json'
ml_timings_file = BENCHMARK_DIR / f'from_DFT_relaxed_structures_{CPU_OR_GPU}' / f'MEGNet_bg_times_{OPTIMIZER}_fmax{FMAX}_maxsteps{MAXSTEPS}_{CPU_OR_GPU}.json'

compositions_file = BENCHMARK_DIR / 'compositions_benchmark.json'
out_json =  BENCHMARK_DIR / 'bandgap_benchmark.json'

if dft_bg_file.exists():
    logger.info(f'Reading DFT data {dft_bg_file}')
    dft_data = json.load(dft_bg_file.open('r'))
else:
    logger.info(f'DFT data file {dft_bg_file} does not exist. Constructing DFT dict and saving data.')
    dft_data = write_dft_bg_json(dft_bg_file)

logger.info(f'Reading ML data {ml_bg_file}')
ml_data = json.load(ml_bg_file.open('r'))

if not dft_timings_file.exists():
    json.dump(get_DFT_bandgap_times(list(dft_data.keys())), dft_timings_file.open('w'))
dft_times = json.load(dft_timings_file.open('r'))
ml_times = json.load(ml_timings_file.open('r'))

if not compositions_file.exists():
    hse_dir = DFT_DIR / 'HSE_Bandgap_calculations' / 'VASP-random-HSE_BG'
    json.dump({stt_id: Structure.from_file(hse_dir / stt_id / 'POSCAR').composition.reduced_formula for stt_id in dft_data}, compositions_file.open('w'))
compositions = json.load(compositions_file.open('r'))

summary_dict = write_summary_json(out_json, dft_data, ml_data, dft_times, ml_times, compositions)



diffs_arr = np.array([dat['abs_diff_bg'] for dat in summary_dict.values()])
logger.info('Mean diff =  %s', np.mean(diffs_arr))
logger.info('Std =  %s', np.std(diffs_arr))
logger.info('Min =  %s', np.min(diffs_arr))
logger.info('Max =  %s', np.max(diffs_arr))

dft_timings_arr = np.array([dat['time_DFT'] for dat in summary_dict.values()])
logger.info('\nMean DFT time =  %s', np.mean(dft_timings_arr))
logger.info('Std =  %s', np.std(dft_timings_arr))
logger.info(f'Min = {np.min(dft_timings_arr)} --> {min(dft_times, key=dft_times.get)}')

ml_timings_arr = np.array([dat['time_MEGNet'] for dat in summary_dict.values()])
logger.info('\nMean MEGNet time =  %s', np.mean(ml_timings_arr))
logger.info('Std =  %s', np.std(ml_timings_arr))




