#!/bin/bash
#SBATCH --partition=std-1j
#SBATCH -n 25
#SBATCH -N 1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=0-03:00
#SBATCH --array=0-207
#SBATCH --output=slurm_outs/slurm-%a.out

MainDir='/gpfs/groups/gc098/yy1098/DIMENSIONALITY_REDUCTION'

apptainer_sif=/gpfs/groups/gc098/yy1098/apptainers/mace_cpu-openmpi_5.0.9/mace_cpu-openmpi_5.0.9.sif
python_script="${MainDir}/halide_features_mpi.py"

## CPU execution
mpirun -n ${SLURM_NTASKS} /usr/bin/apptainer exec -B /etc/ssh -B /gpfs -B /mnt/automountdir/gpfs -B /usr/bin/sinfo -B /usr/bin/squeue -B /usr/bin/sbatch -B /usr/lib64/slurm/ -B /usr/lib64/libmunge.so.2 -B /run $apptainer_sif python3.11 $python_script

echo "Finished!"
