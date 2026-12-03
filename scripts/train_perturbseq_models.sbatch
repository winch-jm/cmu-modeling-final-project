#!/bin/bash
#SBATCH --job-name=perturbseq-pca32
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%j.out
#SBATCH --error=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%j.err

set -euo pipefail
cd /home/jwinchel/modsim-perturb/cmu-modeling-final-project
source /home/jwinchel/miniconda3/etc/profile.d/conda.sh
conda activate rctd
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python -u scripts/train_perturbseq_models.py --pca-components 32 "$@"
