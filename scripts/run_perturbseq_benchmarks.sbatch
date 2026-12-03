#!/bin/bash
#SBATCH --job-name=perturbseq-protocols
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --array=0-34%4
#SBATCH --output=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%A_%a.out
#SBATCH --error=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%A_%a.err

set -euo pipefail
cd /home/jwinchel/modsim-perturb/cmu-modeling-final-project
source /home/jwinchel/miniconda3/etc/profile.d/conda.sh
conda activate rctd
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python -u scripts/run_perturbseq_benchmarks.py run --index "$SLURM_ARRAY_TASK_ID" "$@"
