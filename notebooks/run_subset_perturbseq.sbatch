#!/bin/bash
#SBATCH --job-name=subset-perturbseq
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%j.out
#SBATCH --error=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%j.err

set -euo pipefail

project_root=/home/jwinchel/modsim-perturb/cmu-modeling-final-project
notebook_dir="$project_root/notebooks"
data_dir="${PERTURB_DATA_DIR:-/work/magroup/skrieger/Syndri/perturb}"

cd "$notebook_dir"
export PERTURB_TARGET_LIMIT="${PERTURB_TARGET_LIMIT:-1000}"
export PERTURB_OUTPUT_DIR="${PERTURB_OUTPUT_DIR:-$notebook_dir/project_data_${PERTURB_TARGET_LIMIT}}"
export PERTURB_ANNOTATION_OUTPUT_DIR="$PERTURB_OUTPUT_DIR/qc_subset_go_bp"
export PERTURB_REUSE_CACHE="${PERTURB_REUSE_CACHE:-1}"
export PERTURB_SEPARATE_TEST_FILES=0
export PERTURB_REQUIRE_PSEUDOBULK=1
export PERTURB_SKIP_UMAP=1
if [[ -e "$PERTURB_OUTPUT_DIR/benchmark_manifest.json" && "${PERTURB_ALLOW_OVERWRITE:-0}" != 1 ]]; then
  echo "Output already contains a subset manifest: $PERTURB_OUTPUT_DIR. Choose a fresh PERTURB_OUTPUT_DIR."
  exit 1
fi
mkdir -p "$PERTURB_OUTPUT_DIR"

source /home/jwinchel/miniconda3/etc/profile.d/conda.sh
conda activate rctd

export PERTURB_DATA_DIR="$data_dir"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/perturbseq-mpl-${SLURM_JOB_ID}"

jupyter nbconvert \
  --to notebook \
  --execute \
  --ExecutePreprocessor.timeout=-1 \
  --output "SubsetPerturbSEQ_${PERTURB_TARGET_LIMIT}.executed" \
  --output-dir "$notebook_dir" \
  SubsetPerturbSEQ.ipynb

echo "Notebook execution completed. Outputs are in $PERTURB_OUTPUT_DIR"
