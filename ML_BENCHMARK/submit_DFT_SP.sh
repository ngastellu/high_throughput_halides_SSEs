#!/bin/bash

# Pablo: July 18, 2025
# This script automatically submits a job_array of 20 arrays, each running ML_structures-universal_calculator.py on a different subset of the 1000 structures of the benchmark of phase2.
# It should be executed using ./many_submits-ML_stts-universal_calculator.sh

# To edit it, simply remove/copy the string lists.
# Example: to only run CHGNet and M3GNet-PES
# level_list="CHGNet M3GNet-PES"

# Note: If using the script differently, one should always check/modify/change these variables:
# - level_list
# - fromWHERE_list
# - relax
# - START_RELAX_IF_SP
# - OPTIMIZER
# - FMAX
# - CPU_or_GPU
# - partition
# - mem
# - path_to_cpu_container, path_to_gpu_container

MainDir="${PWD}"

# List of ML models you want to use
level_list="CHGNet M3GNet-PES CHGNet-MPtrj-PES-2.7M DeepMD-openlam DeepMD-mptrj MACE-MP MACE-OMAT MatterSim"

# List of starting structures 
# MLIP already relaxed structures
#fromWHERE_list="CHGNet M3GNet-PES CHGNet-MPtrj-PES-2.7M DeepMD-openlam DeepMD-mptrj MACE-MP MACE-OMAT MatterSim"
# DFT already relaxed structures, or unrelaxed structures (volume scaled or not)
#fromWHERE_list="DFT_relaxed_structures unrelaxed_structures unrelaxed_structures-scaled unrelaxed_structures-scaled_m100 unrelaxed_structures-scaled_p100"
fromWHERE_list=("unrelaxed_structures-scaled") # <--- !!! use new ref structures !!!
relax=False #False
START_RELAX_IF_SP="" #unrelaxed_structures-scaled"
OPTIMIZER="FIRE" #"LBFGS BFGS BFGSLineSearch GPMin MDMin SciPyFminBFGS SciPyFminCG"

FMAX=0.1
MAXSTEPS=250

CPU_or_GPU=CPU # or GPU
partition=std-1j #amd #or gpu
mem=8G


# How to name the output
typeCALC=SP
if [[ $relax == True ]]; then
    typeCALC=relax
    START_RELAX_IF_SP=""
fi

python_script=$MainDir/ML_structures-universal_calculator.py
slurm_folder_name=$typeCALC-$OPTIMIZER-fmax$FMAX-maxsteps$MAXSTEPS


if [[ $START_RELAX_IF_SP != "" ]]; then
	slurm_folder_name=$typeCALC-start_from_${START_RELAX_IF_SP}-$OPTIMIZER-fmax$FMAX-maxsteps$MAXSTEPS
fi


mkdir -p "$MainDir/batch_submits"


for level in $level_list; do

    if [[ "$level" == "MatterSim" ]]; then
        path_to_cpu_container=/gpfs/groups/gc098/apptainers/mattersim-cpu.sif
        path_to_gpu_container=/gpfs/groups/gc098/apptainers/mattersim-gpu.sif
    elif [[ "$level" == "EQFV2" ]]; then
        path_to_cpu_container=/gpfs/groups/gc098/apptainers/equiformer-cpu.sif
        path_to_gpu_container=/gpfs/groups/gc098/apptainers/equiformer-gpu.sif
    elif [[ "$level" == DeepMD* ]]; then
        path_to_cpu_container=/gpfs/groups/gc098/apptainers/deepmd-cpu.sif
        path_to_gpu_container=/gpfs/groups/gc098/apptainers/deepmd-gpu.sif
    elif [[ "$level" == "CHGNet" ]]; then
        path_to_cpu_container=/gpfs/groups/gc098/apptainers/chgnet-cpu.sif
        path_to_gpu_container=/gpfs/groups/gc098/apptainers/chgnet-gpu.sif
    elif [[ "$level" == MACE* ]]; then
        path_to_cpu_container=/gpfs/groups/gc098/apptainers/mace-cpu.sif
        path_to_gpu_container=/gpfs/groups/gc098/apptainers/mace-gpu.sif
    elif [[ "$level" == "M3GNet-PES" || "$level" == "CHGNet-MPtrj-PES-2.7M" ]]; then
        path_to_cpu_container=/gpfs/groups/gc098/apptainers/matgl-cpu.sif
        path_to_gpu_container=/gpfs/groups/gc098/apptainers/matgl-gpu.sif
    else
        echo "This script was not made to use $level. Exitting."
        exit 1
    fi

for STTfromWHERE in $fromWHERE_list; do
    mkdir -p $MainDir/from_${level}_$CPU_or_GPU
    submit_file=$MainDir/batch_submits/job_array-$level-from_$STTfromWHERE-$typeCALC-$CPU_or_GPU-$OPTIMIZER.sh

    cat << EOF > $submit_file
#!/bin/bash
#SBATCH --mail-type NONE
#SBATCH --output slurm_outputs/$slurm_folder_name/$level-$typeCALC-from_$STTfromWHERE/$level-$typeCALC-$CPU_or_GPU-batch_ID-%a
#SBATCH --partition $partition
#SBATCH --job-name $level-$typeCALC
#SBATCH --mem $mem
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --array 0-19

script_name="run_amd.slurm"
script_version="1.0.0"
signal_handler() {
	pkill --parent "${$}"
}

trap signal_handler TERM

MainDir=${PWD}

cd ${MainDir}

#Execution
export level=$level
export STTfromWHERE=$STTfromWHERE
export relax=$relax
export cpu_or_gpu=$CPU_or_GPU
export OPTIMIZER=$OPTIMIZER
export FMAX=$FMAX
export MAXSTEPS=$MAXSTEPS
export BATCH_ID=\${SLURM_ARRAY_TASK_ID}
export START_RELAX_IF_SP=$START_RELAX_IF_SP

if [ $CPU_or_GPU == GPU ]; then
    apptainer run --nv -B /gpfs -B /state/partition1 $path_to_gpu_container python3 $python_script
else
    apptainer run -B /gpfs -B /state/partition1 $path_to_cpu_container python3 $python_script
fi

exit

EOF

    sbatch $submit_file
    sleep 0.2 # Afin de ne pas "mitrailler" le scheduler
done
done
exit
