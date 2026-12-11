#!/bin/bash

#SBATCH -N 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=32G


# This script is meant to be called by 'launch_MD_same_jobs.py', which supplies
# the rest of the flags to `sbatch`.
# This script distributes MD jobs among different CPUs on the same nodes, and 
# launches a new job whenever one finishes, until all of its allocated jobs
# are done running.


script_name="run_std.slurm"
script_version="1.0.0"

signal_handler() {
    pkill --parent "${$}"
}
trap signal_handler TERM


## PARAMETERS
MainDir=${PWD}
TEMPERATURE=$1
candidates_file="$2"
indices_file="$3"


candidate_mat_ids=($(cat "$candidates_file"))

apptainer_path=/gpfs/groups/gc098/yx0194/apptainers/matgl-cpu.sif
python_script=$MainDir/run_MD_pipeline.py

# Nb of simultaneous jobs determined by nb of CPUs allocated
MAX_JOBS=${SLURM_NTASKS}

run_job () {

    local idx=$1
    local MAT_ID=${candidate_mat_ids[$idx]}

    WorkDir=$MainDir/M3GNet-PES_633-Berendsen-Langevin-500k_steps/mat_id-${MAT_ID}/${TEMPERATURE}K

    mkdir -p ${WorkDir}
    cd ${WorkDir}

    if [ -f 'stdout.err' ]; then
        rm 'stdout.err'
    fi

    echo "Running MAT_ID=${MAT_ID}"
    echo "Working directory: ${WorkDir}"

    export TEMPERATURE=$TEMPERATURE
    export MAT_ID=$MAT_ID

    srun --exclusive -N1 -n1 \
        apptainer run -B /gpfs -B /state/partition1 \
        $apptainer_path \
        python3 $python_script > ${WorkDir}/stdout.log 2> ${WorkDir}/stderr.log
}

firstlast_indices=($(cat "$indices_file"))

# Find the line associated with this task in the array in indices_file
ii_task=$SLURM_ARRAY_TASK_ID
task_indices=${firstlast_indices[${ii_task}]}

# Indices line is of the form "${ifirst}-${ilast}"
# We must therefore split the line at the '-' to extact the necessary indices
ifirst=${task_indices%-*}
ilast=${task_indices#*-}

# Launch jobs in batches
for (( ii=$ifirst ; ii<=$ilast ; ii++ )); do

    run_job $ii &

    # Wait until fewer than MAX_JOBS background jobs remain
    while [ "$(jobs -r | wc -l)" -ge "$MAX_JOBS" ]; do
        sleep 2
    done

done

wait

echo "All simulations finished!"
