#!/bin/bash

feature_type="$1"
nfolds=-1

if [ $# == 2 ]; then
    sigma_threshold=$2
else
    sigma_threshold=1
fi

slurm_out_dir="slurm_outs/logistic_regression_Nico/${feature_type}"



if [[ "$feature_type" == 'compositions' ]]; then
    sbatch --array=1-6,13-15 --mem=4G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold
    sbatch -n 64 -N 1 --array=7-12 --mem-per-cpu=4G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold 

elif [[ "$feature_type" == 'all_anions' ]] ; then
    sbatch --array=1-6,17-20 --mem=4G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold
    sbatch -n 64 -N 1 --array=7-16 --mem-per-cpu=4G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold

elif [[ "$feature_type" == 'all' ]]; then
    # nfolds=1 #no CV for mixed feature types
    #sbatch --array=2-4 -n 64 -N 1 --mem-per-cpu=8G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold
    #sbatch --array=5-7 -n 192 --mem-per-cpu=10G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold
    #sbatch --array=8-10 -n 400 --mem-per-cpu=8G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold
    #sbatch --array=2-4,34-35 --mem-per-cpu=8G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold
    #sbatch --array=5-10,27-33 -n 192 --mem-per-cpu=8G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold
    sbatch --array=9 -n 600 --mem-per-cpu=8G --output="${slurm_out_dir}/slurm-%a.out" submit_logreg.sh $feature_type $nfolds $sigma_threshold

else
    echo "Unexpected value for feature type: $feature_type"
    echo "Valid arguments are: 'compositions', 'all_anions', and 'all'."
    exit 1
fi

