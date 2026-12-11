#!/bin/bash
#SBATCH --job-name=d8-kshot
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-8%3
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=02:00:00
#SBATCH --output=staging/d8-k-%A-%a.log
set -euo pipefail
cd "$HOME/native_d8_B101_20261210"
export PYTHONPATH="$HOME/clip_visual_20261210/deps:$PWD"
export MPLBACKEND=Agg XFORMERS_DISABLED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
/hpc2ssd/softwares/anaconda3/envs/pytorch_gpu_2.0.1/bin/python -u experiments/native_kshot/run.py "$SLURM_ARRAY_TASK_ID"
