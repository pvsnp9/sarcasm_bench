#!/bin/bash
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --job-name=llama3-70b
#SBATCH --output=/projects/mzampier/delta/sarcasm_bench/outputs/%u/llama3.out
#SBATCH --error=/projects/mzampier/delta/sarcasm_bench/outputs/%u/llama3.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=12
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --mem-per-cpu=40GB
#SBATCH --export=ALL
#SBATCH --time=5-00:00:00

# Method A: use Slurm’s export directive to override any inherited HF_HOME
#SBATCH --export=ALL,HF_HOME=/projects/mzampier/HF_CACHE

set echo
umask 0027

# to see ID and state of GPUs assigned
# nvidia-smi

# module load gnu10                           
# module load python/3.9.9-jh
# module load cuda/12.4.0
# export PYTHONPATH=/projects/mzampier/python-packages/projectX:$PYTHONPATH
source ~/miniconda3/etc/profile.d/conda.sh 
conda activate delta || { echo "Failed to activate the conda env (delta)"; exit 1; }

echo "HF_HOME is now set to: $HF_HOME"

# set PyTorch allocator to avoid fragmentation
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:256,expandable_segments:True"


python llama3.py || { echo "Python script failed"; exit 1; }
