#!/bin/bash
#SBATCH --mail-type NONE
#SBATCH --output slurm_outs/resubs_300K_2026-07-15_2/slurm-%a.out
#SBATCH --job-name M3GNet
#SBATCH --partition std
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --mem 33G
#SBATCH --array=0-1


script_name="run_std.slurm"
script_version="1.0.0"
signal_handler() {
	pkill --parent "\${$}"
}
trap signal_handler TERM

crashed_mat_ids=($(cat 'unfinished_300K.txt'))

## PARAMETERS
MainDir=${PWD}
MAT_ID=${crashed_mat_ids[$SLURM_ARRAY_TASK_ID]}
TEMPERATURE=300

###########
WorkDir=$MainDir/M3GNet-PES_633-Berendsen-Langevin-500k_steps/mat_id-${MAT_ID}/${TEMPERATURE}K

# Creates the WorkDir if it doesn't exist
mkdir -p ${WorkDir}
ln -s ${MainDir}/md_run_status_check.py ${WorkDir}
# Enter the WorkDir
cd ${WorkDir}
# Prints some information
echo "JOBID: ${SLURM_ARRAY_JOB_ID}"
echo "Mat ID: $MAT_ID"
echo "nb_nodes: ${SLURM_NNODES}, nb_tasks: ${SLURM_NTASKS}"
echo "Working in this directory: $WorkDir"
echo "Running the MLMD on a CPU"

## Apptainer path
apptainer_path=/gpfs/groups/gc098/yx0194/apptainers/matgl-cpu.sif
python_script=$MainDir/run_MD_pipeline.py

# Export variables that will be read by the python code
export TEMPERATURE=$TEMPERATURE
export MAT_ID=$MAT_ID
# Run the apptainer
apptainer run -B /gpfs -B /state/partition1 $apptainer_path python3 $python_script
# Useful to track which job correctly finished
echo "Finished!"

exit
