#!/bin/bash
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=slurm-%x-%j.log
set -euo pipefail
umask 077
cd "$HOME/native_d8_B101_20261210"
test -e staging/inputs.ready
export PYTHONPATH="$HOME/clip_visual_20261210/deps:$PWD"
export MPLCONFIGDIR="$PWD/staging/mpl-${SLURM_JOB_ID}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XFORMERS_DISABLED=1
py=/hpc2ssd/softwares/anaconda3/envs/pytorch_gpu_2.0.1/bin/python
"$py" -c 'import torch; print(torch.__version__,torch.cuda.get_device_name(0),flush=True)'
case "$1" in
    smoke) "$py" -u experiments/native_d8_continuation/train.py --arm C --smoke ;;
    B|C) "$py" -u experiments/native_d8_continuation/train.py --arm "$1" ;;
    evaluate)
        "$py" -u experiments/native_d8_continuation/evaluate.py
        out=outputs/part3/native_d8_continuation
        test -s "$out/target/COMPLETE.json"
        (cd "$out" && find B C target -type f \( -name '*.csv' -o -name '*.md' -o -name '*.json' \) -print0 |
            tar --null -czf "$HOME/native_d8_B101_20261210/staging/report.partial" -T -)
        mv staging/report.partial staging/report.tar.gz
        sha256sum staging/report.tar.gz > staging/report.sha256
        ;;
    *) exit 2 ;;
esac
