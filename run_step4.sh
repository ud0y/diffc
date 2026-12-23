#!/bin/bash
#SBATCH --job-name=reeves_step4
#SBATCH --account=def-sadafsk_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus-per-node=h100:1
#SBATCH --time=00:25:00
#SBATCH --output=step4_%j.out
#SBATCH --error=step4_%j.err

set -eo pipefail

# Load modules
module load StdEnv/2023
module load python/3.11.5
module load cuda/13.2
module load rust/1.85.0

# Activate virtual environment
source "$SCRATCH/diffc-fir/venv/bin/activate"

# Configure local model caches
export HF_HOME="$HOME/models/huggingface"
export TORCH_HOME="$HOME/models/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

cd "$HOME/diffc"

echo "Job ID: $SLURM_JOB_ID"
echo "Running on: $(hostname)"
echo "Start time: $(date)"

nvidia-smi

python -u reeves_step4.py

echo "End time: $(date)"
