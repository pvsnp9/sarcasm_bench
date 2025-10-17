#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --job-name=OpenFlammigo
#SBATCH --output=/projects/mzampier/delta/sarcasm_bench/outputs/%u/openflammingo.out
#SBATCH --error=/projects/mzampier/delta/sarcasm_bench/outputs/%u/openflammingo.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=12
#SBATCH --gres=gpu:A100.40gb:1
#SBATCH --mem-per-cpu=40GB
#SBATCH --export=ALL
#SBATCH --time=3-00:00:00

set echo
umask 0027

# Method A: use Slurm’s export directive to override any inherited HF_HOME
#SBATCH --export=ALL,HF_HOME=/projects/mzampier/HF_CACHE

# to see ID and state of GPUs assigned
# nvidia-smi

# module load gnu10                           
# module load python/3.9.9-jh
# module load cuda/12.4.0
# export PYTHONPATH=/projects/mzampier/python-packages/projectX:$PYTHONPATH
source ~/miniconda3/etc/profile.d/conda.sh 
conda activate delta || { echo "Failed to activate the conda env (delta)"; exit 1; }

echo "HF_HOME is now set to: $HF_HOME"

python openflamingov1.py || { echo "Python script failed"; exit 1; }
