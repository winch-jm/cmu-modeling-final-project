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
data_dir=/work/magroup/skrieger/Syndri/perturb

cd "$notebook_dir"
mkdir -p project_data

source /home/jwinchel/miniconda3/etc/profile.d/conda.sh
conda activate rctd

export PERTURB_DATA_DIR="$data_dir"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

jupyter nbconvert \
  --to notebook \
  --execute \
  --ExecutePreprocessor.timeout=-1 \
  --output SubsetPerturbSEQ.executed \
  --output-dir "${SLURM_TMPDIR:-/tmp}" \
  SubsetPerturbSEQ.ipynb

echo "Notebook execution completed. Outputs are in $notebook_dir/project_data"
