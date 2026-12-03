#!/bin/bash
#SBATCH --job-name=gene-embedding-umap
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%j.out
#SBATCH --error=/home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks/logs/%x-%j.err

set -euo pipefail

cd /home/jwinchel/modsim-perturb/cmu-modeling-final-project/notebooks
source /home/jwinchel/miniconda3/etc/profile.d/conda.sh
conda activate rctd

export PERTURB_DATA_DIR=/work/magroup/skrieger/Syndri/perturb
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"

jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 GeneEmbeddingUMAP.ipynb

echo "UMAP notebook, coordinate cache, and figures saved."
