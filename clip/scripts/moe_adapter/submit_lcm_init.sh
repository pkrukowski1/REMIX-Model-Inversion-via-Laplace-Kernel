#!/bin/bash
# MoE-Adapter on CIFAR-100 and CUB (10 tasks, as in Table 2): PMI with the LCM start (--init_cov lcm,
# inversion/dream_init.py), its current settings (no tuning), 5 seeds. The class order is the same for every seed
# (ORDER_SEED, default 1993, the configs' order), so the seed changes only the training randomness, as in the ResNet
# runs. Run from the CLIP code directory:
#
#   bash scripts/moe_adapter/submit_lcm_init.sh                                                  # 2 x 5 = 10 runs
#   DATASETS=cifar bash scripts/moe_adapter/submit_lcm_init.sh                                   # CIFAR-100 only, 5 runs
#   METHODS="pmi" bash scripts/moe_adapter/submit_lcm_init.sh                                    # PMI, same tasks
#   METHODS="pmi_init_diag" SEEDS="1993 1994 1995" bash scripts/moe_adapter/submit_lcm_init.sh   # diagonal control
#   FIRST=full METHODS="pmi pmi_init_lcm" bash scripts/moe_adapter/submit_lcm_init.sh   # map at 14 x 14, LCM start too
#   FIRST=full KL=real bash scripts/moe_adapter/submit_lcm_init.sh      # + every channel against the fitted statistics
#   MAP=1 bash scripts/moe_adapter/submit_lcm_init.sh                   # every input from the LCM, PMI's schedule
#   SPACE=noise bash scripts/moe_adapter/submit_lcm_init.sh             # inversion in the LCM's noise (Matheron)
#   DATASETS=domainnet METHODS="pmi real_replay" SEEDS=1993 bash scripts/moe_adapter/submit_lcm_init.sh   # DomainNet,
#                                                                       # 5 tasks of 69 classes: PMI and its headroom
#
# Results: $BASE_PATH/<dataset>_order<ORDER_SEED>/<method>/seed_<seed>/results.json, apart from the runs whose class
# order follows the seed. Other task splits: ORDER_SEED=1993 METHODS=pmi_init_lcm bash
# scripts/moe_adapter/submit_task_splits.sh. Any extra arguments are passed to sbatch. Finished runs (results.json
# present) are skipped. Summarise with: python tools/collect_rebuttal.py (paired differences with PMI where both ran).
# Each run gets the smallest A100 (MIG slice or whole card) with at least GPU_GB GB (default 16); GRES=gpu:<type>:1
# overrides.

set -eo pipefail

export DATASETS="${DATASETS:-cifar cub}"
export METHODS="${METHODS:-pmi_init_lcm}"
export SEEDS="${SEEDS:-1993 1994 1995 1996 1997}"
export ORDER_SEED="${ORDER_SEED-1993}"   # empty: the class order follows the seed
export BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/CLIP/moe_adapter/rebuttal}"
export CODE_DIR="${CODE_DIR:-$(pwd)}"
export INCREMENT=""   # task split of the configs (10 tasks)
export FIRST="${FIRST:-grow}"   # full: the replayed map at 14 x 14 for the first layer, LCM start for it too
export MAP="${MAP:-0}"                     # 1 (pmi_init_*): the replayed map started from its fitted Gaussian too
export SPACE="${SPACE:-input}"                 # noise (pmi_init_*): inversion in the noise of the fitted Gaussian
export KL="${KL:-pmi}"          # real (pmi_init_*): every channel against the fitted statistics
MAX_PARALLEL="${MAX_PARALLEL:-}"   # empty: no limit
GPU_GB="${GPU_GB:-16}"

read -r -a DS <<< "$DATASETS"
read -r -a MS <<< "$METHODS"
read -r -a SS <<< "$SEEDS"
N_RUNS=$(( ${#DS[@]} * ${#MS[@]} * ${#SS[@]} ))
(( N_RUNS > 0 )) || { echo "Nothing to submit"; exit 1; }
NAME="moe_$(echo "$METHODS" | sed 's/pmi_init_//g; s/ /+/g')"   # e.g. moe_lcm, moe_pmi
[[ "$FIRST" == full ]] && NAME+="_full"
[[ "$MAP" == 1 ]] && NAME+="_map"
[[ "$SPACE" == noise ]] && NAME+="_noise"
[[ "$KL" == real ]] && NAME+="_real"

mkdir -p "$BASE_PATH/logs"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FOLDERS=$(for (( i = 0; i < N_RUNS; i++ )); do DRY_RUN=1 SLURM_ARRAY_TASK_ID=$i bash "$SCRIPT_DIR/rebuttal_array.sh" |
          sed -n 's/.* method=\([^ ]*\) .*/\1/p'; done | sort -u | tr '\n' ' ')
source "$SCRIPT_DIR/gpu.sh"
GPU=$(gpu_options "$GPU_GB") || exit 1
read -r -a GPU_OPTS <<< "$GPU"

echo "MoE-Adapter, the configs' task splits (10 tasks, DomainNet 5): $N_RUNS runs${MAX_PARALLEL:+ (max $MAX_PARALLEL at once)}"
echo "  datasets:    $DATASETS"
echo "  methods:     $METHODS"
echo "  seeds:       $SEEDS"
if [[ -n "$ORDER_SEED" ]]; then
    echo "  class order: seed $ORDER_SEED for every run"
else
    echo "  class order: the run's seed"
fi
echo "  inversion:   first layer $FIRST, map start $([[ "$MAP" == 1 || "$FIRST" == full ]] && echo fitted || echo "PMI's"), inversion in the $SPACE, input loss $KL (fitted start, noise and real loss: pmi_init_* only)"
echo "  results:     $BASE_PATH/<dataset>${ORDER_SEED:+_order$ORDER_SEED}/<folder>/seed_<seed>/results.json"
echo "  folders:     $FOLDERS"
echo "  logs:        $BASE_PATH/logs/${NAME}_<job>_<index>.out"
echo "  GPU:         $GPU (at least $GPU_GB GB)"

sbatch --export=ALL \
       --job-name="$NAME" \
       --array=0-$(( N_RUNS - 1 ))${MAX_PARALLEL:+%$MAX_PARALLEL} \
       --output="$BASE_PATH/logs/%x_%A_%a.out" \
       "${GPU_OPTS[@]}" \
       "$@" \
       "$SCRIPT_DIR/rebuttal_array.sh"
