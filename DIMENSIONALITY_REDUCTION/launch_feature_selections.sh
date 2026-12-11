#!/bin/bash


# Launch Gaussian process regressions
sbatch submit_gpr_serial.sh
sbatch submit_gpr_mpi.sh

# Launch linear regressions
sbatch submit_linreg_serial.sh
