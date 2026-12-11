#!/bin/bash
#SBATCH --account=rrg-bevankir-ad
#SBATCH --cpus-per-task=1
#SBATCH --time=0-16:00


if [ $# != 3 ]; then
    echo 'This script should ideally not be called directly; it is meant to be launched using `launch_logregs.sh`.'
    echo 'It expects 2 command line arguments: feature_type, nfolds, and sigma_threshold.'
    exit 1
fi

module load mpi4py

# Variables used in Python script
export MODEL_TYPE='logistic_regression'
export NFEATURES=$SLURM_ARRAY_TASK_ID

export FEATURE_TYPE=$1
export NFOLDS=$2
export SIGMA_THRESHOLD=$3

echo '**********************************'
echo "SLURM_JOB_ID: $SLURM_JOB_ID "
echo "SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_JOB_ID "
echo '**********************************'

# Check if multiple CPUs are required, if so: invoke python script using srun
if [[ -n $SLURM_NTASKS ]]; then
    srun python select_features.py
else
    python select_features.py
fi

if [ $? -eq 0 ]; then
    echo "Finished!"
else
    echo 'Crashed!'
fi
