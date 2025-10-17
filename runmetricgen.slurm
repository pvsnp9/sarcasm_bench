#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --job-name=metric_gen
#SBATCH --output=/projects/mzampier/delta/sarcasm_bench/outputs/%u/metric_gen.out
#SBATCH --error=/projects/mzampier/delta/sarcasm_bench/outputs/%u/metric_gen.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=12
#SBATCH --gres=gpu:A100.40gb:1
#SBATCH --mem-per-cpu=20GB
#SBATCH --export=ALL
#SBATCH --time=0-05:00:00

set echo
umask 0027

# to see ID and state of GPUs assigned
# nvidia-smi

# module load gnu10                           
# module load python/3.9.9-jh
# module load cuda/12.4.0
# export PYTHONPATH=/projects/mzampier/python-packages/projectX:$PYTHONPATH
source ~/miniconda3/etc/profile.d/conda.sh 
conda activate nlg_metrics_env || { echo "Failed to activate the conda env (nlg_metrics_env)"; exit 1; }


python compute_all_exp_score.py || { echo "Python script failed"; exit 1; }
