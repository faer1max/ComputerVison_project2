#!/bin/bash
set -eu
cd "$HOME/clip_visual_20261210"
job=$(cat array.id)
[[ "$job" =~ ^[0-9]+$ ]]
for _ in $(seq 1 360); do
    shopt -s nullglob
    parts=(bulk_*.ready)
    if (( ${#parts[@]} == 13 )); then
        count=$(find outputs/part3/clip_visual_frozen/prefix -maxdepth 1 -name '*.npy' | wc -l)
        test "$count" -eq 500
        test -s worker-help.log
        touch staging.ready
        /opt/slurm/bin/scontrol release "$job"
        date
        exit 0
    fi
    sleep 10
done
echo "B-fold staging incomplete after 60 minutes" >&2
exit 1
