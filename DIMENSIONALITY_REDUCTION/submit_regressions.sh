#!/bin/bash
#SBATCH --account=rrg-bevankir-ad
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --output=slurm_outs/slurm_regression.out
#SBATCH --error=slurm_outs/slurm_regression.err


python_script='regression_pipeline_simple.py'

## CPU execution
srun python $python_script 

echo "Finished!"
