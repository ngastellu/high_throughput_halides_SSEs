#!/bin/bash
#SBATCH --account=rrg-bevankir-ad
#SBATCH --mem=4G
#SBATCH --time=0-04:00
#SBATCH --array=1-2,18-20
#SBATCH --output=slurm_outs/gaussian_process_regression_Nico/slurm-%a.out


module load mpi4py

# Variables used in Python script
export MODEL_TYPE='gaussian_process_regression'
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
