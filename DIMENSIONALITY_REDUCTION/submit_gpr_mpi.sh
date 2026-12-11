#!/bin/bash
#SBATCH --account=def-bevankir
#SBATCH -n 100
#SBATCH -N 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=0-07:00
#SBATCH --array=3-17
#SBATCH --output=slurm_outs/gaussian_process_regression_Nico/slurm-%a-%t.out


module load mpi4py

# Variables used in Python script
export MODEL_TYPE='gaussian_process_regression'
export NFEATURES=$SLURM_ARRAY_TASK_ID

export FEATURE_TYPE='all_anions'
export RANK_BY='val'

## CPU execution
srun python select_features.py

if [ $? -eq 0 ]; then
    echo "Finished!"
else
    echo 'Crashed!'
fi
