#!/bin/bash
#SBATCH --account=rrg-bevankir-ad
#SBATCH -N 1
#SBATCH --cpus-per-task=1
#SBATCH --time=0-04:00


if [ $# != 2 ]; then
    echo 'This script should ideally not be called directly; it is meant to be launched using `launch_logregs.sh`.'
    echo 'It expects 2 command line arguments: feature_type and nfolds.'
    exit 1
fi

module load mpi4py

# Variables used in Python script
export MODEL_TYPE='logistic_regression'
export NFEATURES=$SLURM_ARRAY_TASK_ID

export FEATURE_TYPE=$1
export NFOLDS=$2

## CPU execution
srun python select_features.py

if [ $? -eq 0 ]; then
    echo "Finished!"
else
    echo 'Crashed!'
fi
