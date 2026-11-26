#!/bin/bash
# The LCM start of the dreams (continual_runner/dream_init.py) with PMI's input loss fixed and the KL term, and its
# diagonal counterpart: both stages of scripts/submit_cov_ablation*.sh in one go. Variants with an alpha grid run
# every value on the first seed, then the selected value on the other seeds (queued behind the first stage, the
# value is selected when each run starts); variants without one run all seeds in the first stage.
# Run from the resnet32 directory:
#
#   bash scripts/submit_sampler.sh                       # lcm_kl_realkl_lcm, diag_kl_realkl_diag: 12 + 8 runs
#   VARIANTS="pmi_realkl_chan pmi_realkl_diag pmi_realkl_lcm lcm_kl_init_lcm diag_kl_init_diag lcm_kl_realkl_lcm diag_kl_realkl_diag" bash scripts/submit_sampler.sh
#   LIST_ONLY=1 bash scripts/submit_sampler.sh           # print the runs, submit nothing
#
# Other variables and extra arguments (to sbatch) as in scripts/submit_cov_ablation.sh.

set -eo pipefail

export VARIANTS="${VARIANTS:-lcm_kl_realkl_lcm diag_kl_realkl_diag}"
export SEEDS="${SEEDS:-1 2 3 4 5}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

OUT=$(bash "$SCRIPT_DIR/submit_cov_ablation.sh" "$@")
echo "$OUT"
N_FINAL=$(STAGE=final COUNT_ONLY=1 bash "$SCRIPT_DIR/cov_ablation_10_task.sh")
if (( N_FINAL == 0 )); then
    exit 0
fi
if [[ "${LIST_ONLY:-0}" == "1" ]]; then
    AFTER=none bash "$SCRIPT_DIR/submit_cov_ablation_final.sh" "$@"
    exit 0
fi
JOB=$(sed -n 's/^Submitted array job \([0-9][0-9]*\).*/\1/p' <<< "$OUT")
[[ -n "$JOB" ]] || { echo "No first-stage job id found; submit the second stage by hand when it has finished."; exit 1; }
AFTER="$JOB" bash "$SCRIPT_DIR/submit_cov_ablation_final.sh" "$@"
