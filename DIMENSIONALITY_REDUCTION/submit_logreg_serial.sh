#!/bin/bash
#SBATCH --account=rrg-bevankir-ad
#SBATCH --mem=4G
#SBATCH --time=0-04:00
#SBATCH --array=1-6,17-20
#SBATCH --output=slurm_outs/logistic_regression_Nico/slurm-%a.out

module load mpi4py

# Variables used in Python script
export MODEL_TYPE='logistic_regression'
export NFEATURES=$SLURM_ARRAY_TASK_ID

export FEATURE_TYPE='all_anions'
export NFOLDS=10

## CPU execution
python select_features.py

if [ $? -eq 0 ]; then
    echo "Finished!"
else
    echo 'Crashed!'
fi
