#!/bin/bash
# VPT-Deep, + PMI and + PMI with the LCM start on CIFAR-100 and CUB-200 (scripts/vpt/run.sh): sizes the array and
# submits it. Run from the CLIP code directory:
#
#   bash scripts/vpt/submit.sh                                 # vpt, pmi, pmi_init_lcm: 2 x 3 x 5 seeds = 30 runs
#   DATASETS=cifar SEEDS=1993 bash scripts/vpt/submit.sh       # quick check: 3 runs (reused by the full submission)
#   BACKBONE=in21k bash scripts/vpt/submit.sh                  # on VPT's ImageNet-21k ViT-B/16
#   FIRST=full METHODS="pmi pmi_init_lcm" bash scripts/vpt/submit.sh   # replayed map at 14 x 14, LCM start for it too
#   FIRST=full KL=real METHODS=pmi_init_lcm bash scripts/vpt/submit.sh # + every channel against the fitted statistics
#   MAP=1 METHODS=pmi_init_lcm bash scripts/vpt/submit.sh              # every input from the LCM, PMI's schedule
#   SPACE=noise METHODS=pmi_init_lcm bash scripts/vpt/submit.sh        # inversion in the LCM's noise (Matheron)
#
# Any extra arguments are passed to sbatch. Summarise with: python3 ../summarize_runs.py --only order1993

set -eo pipefail

export DATASETS="${DATASETS:-cifar cub}"
export METHODS="${METHODS:-vpt pmi pmi_init_lcm}"
export SEEDS="${SEEDS:-1993 1994 1995 1996 1997}"
export ORDER_SEED="${ORDER_SEED-1993}"   # empty: the class order follows the seed
export MASK="${MASK:-2}"                   # with replay, 2: separated softmax; 1: old classes masked on the current data
export BACKBONE="${BACKBONE:-clip}"        # clip (OpenAI CLIP ViT-B/16) or in21k (VPT's ImageNet-21k ViT-B/16)
export FIRST="${FIRST:-grow}"              # full: the replayed map at 14 x 14 for the first layer, LCM start for it too
export MAP="${MAP:-0}"                     # 1 (pmi_init_*): the replayed map started from its fitted Gaussian too
export SPACE="${SPACE:-input}"                 # noise (pmi_init_*): inversion in the noise of the fitted Gaussian
export KL="${KL:-pmi}"                     # real (pmi_init_*): every channel against the fitted statistics
export BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/CLIP/vpt}"
MAX_PARALLEL="${MAX_PARALLEL:-}"   # empty: no limit

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
N_RUNS=$(COUNT_ONLY=1 bash "$SCRIPT_DIR/run.sh")
(( N_RUNS > 0 )) || { echo "Nothing to submit"; exit 1; }
if [[ "$BACKBONE" == in21k && ! -f weights/imagenet21k_ViT-B_16.npz ]]; then
    echo "First download VPT's backbone (from the CLIP code directory):"
    echo "  wget https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz -O weights/imagenet21k_ViT-B_16.npz"
    exit 1
fi
NAME="vpt_$(echo "$METHODS" | sed 's/pmi_init_//g; s/ /+/g')"   # e.g. vpt_vpt+pmi+lcm
[[ "$MASK" == 1 ]] && NAME+="_mask"
[[ "$MASK" == 2 ]] && NAME+="_sep"
[[ "$BACKBONE" == in21k ]] && NAME+="_in21k"
[[ "$FIRST" == full ]] && NAME+="_full"
[[ "$MAP" == 1 ]] && NAME+="_map"
[[ "$SPACE" == noise ]] && NAME+="_noise"
[[ "$KL" == real ]] && NAME+="_real"
FOLDERS=$(for (( i = 0; i < N_RUNS; i++ )); do DRY_RUN=1 SLURM_ARRAY_TASK_ID=$i bash "$SCRIPT_DIR/run.sh" |
          sed -n 's/.* method=\([^ ]*\) .*/\1/p'; done | sort -u | tr '\n' ' ')
mkdir -p "$BASE_PATH/logs"

echo "VPT, 10 tasks: $N_RUNS runs${MAX_PARALLEL:+ (max $MAX_PARALLEL at once)}"
echo "  datasets:    $DATASETS"
echo "  methods:     $METHODS"
echo "  seeds:       $SEEDS"
echo "  backbone:    $BACKBONE$([[ "$MASK" == 1 ]] && echo ', old classes masked with replay')$([[ "$MASK" == 2 ]] && echo ', separated softmax with replay')"
echo "  inversion:   first layer $FIRST, map start $([[ "$MAP" == 1 || "$FIRST" == full ]] && echo fitted || echo "PMI's"), inversion in the $SPACE, input loss $KL (fitted start, noise and real loss: pmi_init_* only)"
if [[ -n "$ORDER_SEED" ]]; then
    echo "  class order: seed $ORDER_SEED for every run"
else
    echo "  class order: the run's seed"
fi
echo "  results:     $BASE_PATH/<dataset>${ORDER_SEED:+_order$ORDER_SEED}/<folder>/seed_<seed>/results.json"
echo "  folders:     $FOLDERS"
echo "  logs:        $BASE_PATH/logs/${NAME}_<job>_<index>.out"

sbatch --export=ALL \
       --job-name="$NAME" \
       --output="$BASE_PATH/logs/%x_%A_%a.out" \
       --array=0-$(( N_RUNS - 1 ))${MAX_PARALLEL:+%$MAX_PARALLEL} \
       "$@" \
       "$SCRIPT_DIR/run.sh"
