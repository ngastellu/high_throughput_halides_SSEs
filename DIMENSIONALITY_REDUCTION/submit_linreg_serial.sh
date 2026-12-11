#!/bin/bash
#SBATCH --account=def-bevankir
#SBATCH --mem=4G
#SBATCH --time=0-02:00
#SBATCH --array=1-20
#SBATCH --output=slurm_outs/linear_regression_Nico/slurm-%a.out

module load mpi4py

# Variables used in Python script
export MODEL_TYPE='linear_regression'
export NFEATURES=$SLURM_ARRAY_TASK_ID

export FEATURE_TYPE='all_anions'
export RANK_BY='val'

## CPU execution
python select_features.py

if [ $? -eq 0 ]; then
    echo "Finished!"
else
    echo 'Crashed!'
fi