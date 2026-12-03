#!/bin/bash
#SBATCH --job-name=perturbseq-report
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%j.out
#SBATCH --error=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%j.err
set -euo pipefail
project_root=/home/jwinchel/modsim-perturb/cmu-modeling-final-project
cd "$project_root"
source /home/jwinchel/miniconda3/etc/profile.d/conda.sh
conda activate rctd
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/perturbseq-report-${SLURM_JOB_ID}"
results_path="${1:?Provide the results directory}"
figures_path="${2:?Provide the presentation figure directory}"
notebook_path="${3:?Provide the results notebook}"
python -u scripts/plot_perturbseq_benchmarks.py --output "$results_path"
python -u scripts/plot_presentation_summary.py --results "$results_path" --output "$figures_path"
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "$notebook_path"
