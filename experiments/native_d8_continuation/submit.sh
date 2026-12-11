#!/bin/bash
set -euo pipefail
umask 077
cd "$HOME/native_d8_B101_20261210"
test -f staging/inputs.ready
exec 9>staging/submit.lock
flock -n 9
script=experiments/native_d8_continuation/gpu.sh
submit() {
    local phase=$1 time=$2
    shift 2
    if [[ -s staging/$phase.id ]]; then cat "staging/$phase.id"; return; fi
    local job
    job=$(/opt/slurm/bin/sbatch --parsable --job-name="d8n-$phase" --time="$time" "$@" "$script" "$phase")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    printf '%s\n' "$job" > "staging/$phase.id"
    echo "$job"
}
smoke=$(submit smoke 01:00:00)
b=$(submit B 12:00:00 --dependency=afterok:"$smoke" --kill-on-invalid-dep=yes)
c=$(submit C 12:00:00 --dependency=afterok:"$smoke" --kill-on-invalid-dep=yes)
if [[ -s staging/evaluate.id ]]; then cat staging/evaluate.id; exit 0; fi
echo "Smoke=$smoke B=$b C=$c"
# --wait provides a completion event to the client responsible for collecting results.
/opt/slurm/bin/sbatch --parsable --wait --job-name=d8n-evaluate --time=16:00:00 \
    --dependency=afterok:"$b":"$c" --kill-on-invalid-dep=yes "$script" evaluate | tee staging/evaluate.id
