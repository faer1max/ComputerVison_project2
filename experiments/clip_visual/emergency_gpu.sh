#!/bin/bash
#SBATCH --job-name=cv-clip-B
#SBATCH --partition=emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --array=101-103%3
#SBATCH --output=fit-%A_%a.log
set -eu
umask 077
cd "$HOME/clip_visual_20261210"
export OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/deps:$PWD/external/AnomalyCLIP:$PWD"
export MPLCONFIGDIR="$PWD/mpl-${SLURM_ARRAY_TASK_ID}"
py=/hpc2ssd/softwares/anaconda3/envs/pytorch_gpu_2.0.1/bin/python
seed="$SLURM_ARRAY_TASK_ID"
mkdir -p results
fit="B-C4-4-$seed"
for _ in $(seq 1 15); do
    test -f staging.ready && break
    sleep 10
done
test -f staging.ready
"$py" -u experiments/clip_visual/hpc_worker.py --bundle bundle.pt --config outputs/part3/clip_visual_frozen/run_manifest.json \
    --cache outputs/part3/clip_visual_frozen/prefix --out "shards/$fit" --fold B --arm C4-4 --seed "$seed"
test -f "shards/$fit/training/B/C4-4/$seed/HPC_COMPLETE.json"
tar -C "shards/$fit/training/B/C4-4" -cf "results/$fit.pending" "$seed"
mv "results/$fit.pending" "results/$fit.tar"
touch "results/$fit.ready"
