import sys
from pathlib import Path
import subprocess as sbp



"""
Submits an array of jobs to run many MD simulations, grouped on the same nodes.
Gives the user the freedom which type of node to use for the jobs.
Assuming each job requires 32GB, the script will require:
    * 5 CPUs on STD nodes;
    * 15 CPUs on AMD nodes.

This script should be called as follows:
python3 launch_MD_same_node_jobs.py <temperature> <node_type> [<nb_jobs>=1]
"""


def split_into_n(lst, n):
    k, m = divmod(len(lst), n)
    return [lst[i*k + min(i, m) : (i+1)*k + min(i+1, m)] for i in range(n)]




main_dir = Path('/gpfs/groups/gc098/yy1098/ML_IONIC_CONDUCTIVITY_step8/')
candidates_file = main_dir / '399_candidates_nico.txt'

temperature = int(sys.argv[1])
node_type = sys.argv[2]

if node_type == 'std' or node_type == 'std-1j':
    ntasks = 5
elif node_type == 'amd':
    ntasks = 15
else:
    raise ValueError(f'Node type {node_type} unrecognized.')

try:
    nb_jobs = int(sys.argv[3])
except:
    nb_jobs = 1
    print(f'Submitting jobs on {nb_jobs} nodes of type {node_type}.')


# Get total nb of candidate matls, while dealing with the fact that same lines in
# candidates_file might be empty.
nb_candidates = 0
for line in candidates_file.open('r'):
    if len(line.strip()) > 0:
        nb_candidates += 1

# Distribute matls between different nodes
ids_dir = main_dir / 'distributed_mat_ids'
Path.mkdir(ids_dir, exist_ok=True)
indices_file = ids_dir / f"mat_ids_{node_type.split('-')[0]}_{nb_jobs}jobs.txt"

sub_arrs = split_into_n(list(range(nb_candidates)), nb_jobs)
with indices_file.open('w') as fo:
    for arr in sub_arrs:
        fo.write(f'{arr[0]}-{arr[-1]}\n')



sbatch_command = ['sbatch',
                  f'--partition={node_type}',
                  f'--array=0-{nb_jobs-1}',
                  f'--ntasks={ntasks}',
                  f'--output=slurm_outs/same_node/jobid-%j/taskid-%a.out',
                  f'--error=slurm_outs/same_node/jobid-%j/taskid-%a.err',
                  'submit_same_node.sh',
                  f'{temperature}',
                  f'{candidates_file}',
                  f'{indices_file}']

try:
    _ = sbp.run(sbatch_command, check=True)
except sbp.CalledProcessError as e:
    print(f'!!! ERROR !!!')
    print(f'The following command failed:\n{e.cmd}\n')
    print(f'STDOUT: {e.stdout}\n')
    print(f'STDERR: {e.stderr}')
