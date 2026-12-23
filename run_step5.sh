#!/bin/bash
#SBATCH --job-name=reeves_step5
#SBATCH --account=def-sadafsk_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus-per-node=h100:1
#SBATCH --time=02:00:00
#SBATCH --output=step5_%j.out
#SBATCH --error=step5_%j.err

set -eo pipefail
module load StdEnv/2023 python/3.11.5 cuda/13.2 rust/1.85.0
source "$SCRATCH/diffc-fir/venv/bin/activate"
export HF_HOME="$HOME/models/huggingface"
export TORCH_HOME="$HOME/models/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
cd "$HOME/diffc"
python -u reeves_step5.py --out "$HOME/reeves_results/step5_${SLURM_JOB_ID:?Submit with sbatch}"
