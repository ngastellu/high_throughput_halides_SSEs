"""Stage 7 - compute the Li diffusion coefficient of every MD run with the He-Mo mean-squared-displacement fit; writes MD_analysis_summary_<T>K_HeMo_max_intervals.json."""

import os
from time import perf_counter
from monty.serialization import dumpfn
from md_run_analysis import MDRunAnalysis
from logging_utils import get_logger
logger = get_logger(__file__)

T = 300
find_start_time = True
time_intervals_nb = -1
spec_dict = {'lower_bound_factor': 0.5,
             'upper_bound_factor': 0.5,
             'minimum_msd_diff': 4.5}

main_directory = 'Test'
current_directory = os.path.join(main_directory, 'ML_IONIC_CONDUCTIVITY_step7')
os.makedirs(current_directory, exist_ok=True)

if time_intervals_nb == -1:
    output_name = f'MD_analysis_summary_{T}K_HeMo_max_intervals.json'
else:
    output_name = f'MD_analysis_summary_{T}K_HeMo_{time_intervals_nb}_intervals.json'
output_path = os.path.join(current_directory, output_name)

with open(os.path.join(current_directory,'399_candidates.txt')) as fo:
    mat_ids = [int(l.strip()) for l in fo.readlines() if len(l.strip()) > 0]

summary_dict = {}
for mat_id in mat_ids:
    logger.info(f'\n--- mat_id-{mat_id} ---')
    init_start = perf_counter()
    mdrun = MDRunAnalysis(mat_id, T, find_start_time=find_start_time)
    init_end = perf_counter()
    logger.info(f'Building MDRunAnalysis took: {init_end - init_start} s')
    diff_start = perf_counter()
    diff_out = mdrun.diff_coef_HeMo_style(spec_dict=spec_dict, time_intervals_nb=time_intervals_nb, load_msds=True, skip_components_fit=True)
    diff_end = perf_counter()
    logger.info(f'Computing D took: {diff_end - diff_start} s')
    summary_dict[f'mat_id-{mat_id}'] = diff_out

dumpfn(summary_dict, output_path)




