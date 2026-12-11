#!/usr/bin/env python3

from pathlib import Path
import subprocess as sbp
from datetime import datetime
from tqdm import tqdm


def check_completed(slurm_output_file, success_string):
    last_line = sbp.run(f'tail -n 1 {slurm_output_file}', shell=True, stdout=sbp.PIPE).stdout.decode().strip()
    return last_line == success_string
    


current_dir = Path('/gpfs/groups/gc098/yy1098/ML_RELAXATION_step2_scaled/')
slurm_output_dir = current_dir / 'slurm_outs'

threshold_month = 3
threshold_day = 22



success_string = 'Finished!'
crashed = []
nchecked = 0

nfiles = int(sbp.run(f'find {slurm_output_dir} -maxdepth 1 -type f | wc -l', shell=True, stdout=sbp.PIPE).stdout.decode())
print(f'Scanning {nfiles} in {slurm_output_dir}...')

for slurm_out in tqdm(slurm_output_dir.iterdir(), total=nfiles):
    # Ignore slurm_outs older than `threshold_day/threshold_month`
    mtime = datetime.fromtimestamp(slurm_out.stat().st_mtime)
    if mtime.month >= threshold_month and mtime.day >= threshold_day:
        nchecked += 1
        completed = check_completed(slurm_out, success_string)
        if not completed:
            crashed.append(slurm_out.name)
    else:
        continue

print(f'Found {len(crashed)} / {nchecked} crashed runs.')

if len(crashed) > 0:
    crashed_file = current_dir / 'crashed_slurm_outs.txt'
    print(f'Saving paths to relevant SLURM outputs to {crashed_file}.')
    with open(crashed_file, 'w') as fo:
        fo.write('\n'.join(crashed))
