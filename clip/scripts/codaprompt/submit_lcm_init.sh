#!/bin/bash
# CODA-Prompt with the LCM start on CIFAR-100 and CUB-200 (scripts/codaprompt/lcm_init.sh): sizes the array and submits
# it. Run from the CLIP code directory:
#
#   bash scripts/codaprompt/submit_lcm_init.sh                          # official recipe, LCM start: 2 x 5 = 10 runs
#   METHODS="coda pmi pmi_init_lcm" bash scripts/codaprompt/submit_lcm_init.sh   # CODA-P, + PMI, + LCM start
#   DATASETS=cub bash scripts/codaprompt/submit_lcm_init.sh             # CUB-200 only
#   BACKBONE=in21k bash scripts/codaprompt/submit_lcm_init.sh           # the official ImageNet-21k ViT-B/16
#   RECIPE=legacy PROMPT=prefix MASK=2 bash scripts/codaprompt/submit_lcm_init.sh   # the earlier CLIP recipe
#   FIRST=full METHODS="pmi pmi_init_lcm" bash scripts/codaprompt/submit_lcm_init.sh   # map at 14 x 14, LCM start too
#   FIRST=full KL=real bash scripts/codaprompt/submit_lcm_init.sh       # + every channel against the fitted statistics
#   MAP=1 bash scripts/codaprompt/submit_lcm_init.sh                    # every input from the LCM, PMI's schedule
#   SPACE=noise bash scripts/codaprompt/submit_lcm_init.sh              # inversion in the LCM's noise (Matheron)
#   SPACE=noise DATASETS=domainnet METHODS="pmi pmi_init_lcm" SEEDS="1993 1994 1995" bash scripts/codaprompt/submit_lcm_init.sh
#                                                                       # DomainNet, 5 tasks of 69 classes: PMI and noise
#
# Any extra arguments are passed to sbatch. Summarise with: python3 ../summarize_runs.py --only order1993

set -eo pipefail

export DATASETS="${DATASETS:-cifar cub}"
export METHODS="${METHODS:-pmi_init_lcm}"
export SEEDS="${SEEDS:-1993 1994 1995 1996 1997}"
export ORDER_SEED="${ORDER_SEED-1993}"   # empty: the class order follows the seed
export RECIPE="${RECIPE:-official}"        # official: as the official CODA-Prompt code; legacy: the earlier CLIP recipe
export BACKBONE="${BACKBONE:-clip}"        # clip (OpenAI CLIP ViT-B/16) or in21k (the official ImageNet-21k ViT-B/16)
export FIRST="${FIRST:-grow}"              # full: the replayed map at 14 x 14 for the first layer, LCM start for it too
export MAP="${MAP:-0}"                     # 1 (pmi_init_*): the replayed map started from its fitted Gaussian too
export SPACE="${SPACE:-input}"                 # noise (pmi_init_*): inversion in the noise of the fitted Gaussian
export KL="${KL:-pmi}"                     # real (pmi_init_*): every channel against the fitted statistics
RESULTS=/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/CLIP
if [[ "$RECIPE" == official ]]; then
    export PROMPT="${PROMPT:-prefix}" MASK="${MASK:-2}" BASE_PATH="${BASE_PATH:-$RESULTS/codaprompt_official}"
else
    export PROMPT="${PROMPT:-token}" MASK="${MASK:-0}" BASE_PATH="${BASE_PATH:-$RESULTS/codaprompt}"
fi
# PROMPT: token or prefix (the official prompts); MASK, with replay: 1 old classes masked on the current data,
# 2 separated softmax (old classes masked on the current data, new classes on the dreams)
MAX_PARALLEL="${MAX_PARALLEL:-}"   # empty: no limit

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
N_RUNS=$(COUNT_ONLY=1 bash "$SCRIPT_DIR/lcm_init.sh")
(( N_RUNS > 0 )) || { echo "Nothing to submit"; exit 1; }
NAME="coda_$(echo "$METHODS" | sed 's/pmi_init_//g; s/ /+/g')"   # e.g. coda_lcm, coda_pmi
[[ "$PROMPT" == prefix ]] && NAME+="_prefix"
[[ "$MASK" == 1 ]] && NAME+="_mask"
[[ "$MASK" == 2 ]] && NAME+="_sep"
[[ "$BACKBONE" == in21k ]] && NAME+="_in21k"
[[ "$FIRST" == full ]] && NAME+="_full"
[[ "$MAP" == 1 ]] && NAME+="_map"
[[ "$SPACE" == noise ]] && NAME+="_noise"
[[ "$KL" == real ]] && NAME+="_real"
FOLDERS=$(for (( i = 0; i < N_RUNS; i++ )); do DRY_RUN=1 SLURM_ARRAY_TASK_ID=$i bash "$SCRIPT_DIR/lcm_init.sh" |
          sed -n 's/.* method=\([^ ]*\) .*/\1/p'; done | sort -u | tr '\n' ' ')
mkdir -p "$BASE_PATH/logs"

echo "CODA-Prompt, the configs' task splits (10 tasks, DomainNet 5): $N_RUNS runs${MAX_PARALLEL:+ (max $MAX_PARALLEL at once)}"
echo "  datasets:    $DATASETS"
echo "  methods:     $METHODS"
echo "  seeds:       $SEEDS"
echo "  recipe:      $RECIPE, backbone $BACKBONE"
echo "  inversion:   first layer $FIRST, map start $([[ "$MAP" == 1 || "$FIRST" == full ]] && echo fitted || echo "PMI's"), inversion in the $SPACE, input loss $KL (fitted start, noise and real loss: pmi_init_* only)"
echo "  prompts:     $PROMPT$([[ "$MASK" == 1 ]] && echo ', old classes masked with replay')$([[ "$MASK" == 2 ]] && echo ', separated softmax with replay')"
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
       "$SCRIPT_DIR/lcm_init.sh"
