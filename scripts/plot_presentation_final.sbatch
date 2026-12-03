#!/bin/bash
#SBATCH --job-name=perturbseq-final-figures
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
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
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/perturbseq-final-${SLURM_JOB_ID}"
python -u scripts/plot_presentation_final.py "$@"
