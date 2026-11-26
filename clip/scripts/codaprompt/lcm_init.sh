#!/bin/bash
#SBATCH --job-name=coda_lcm_init
#SBATCH --qos=normal
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/CLIP/codaprompt/logs/%x_%A_%a.out

# CODA-Prompt (ViT-B/16) on CIFAR-100 and CUB-200, 10 tasks each (DomainNet: DATASETS=domainnet, 5 tasks of 69
# classes, as CODA-Prompt; PMI's ImageNet-R inversion settings), with PMI's inversion replay (alpha_frob = 0) started
# from the LCM fitted to the real block inputs (--init_cov lcm, inversion/dream_init.py), as with MoE-Adapter. The
# class order is the same for every seed (ORDER_SEED, default 1993; empty: the seed's own order). One array task per
# (dataset, method, seed); submit with scripts/codaprompt/submit_lcm_init.sh, which sizes the array.
# Methods: pmi_init_lcm (LCM start), pmi_init_diag (independent coordinates), pmi (PMI's start), coda (no replay).
# RECIPE=official (default): as the official code (GT-RIPL/CODA-Prompt): its transforms, per-epoch cosine schedule,
# drop_last and epochs; results under CLIP/codaprompt_official. RECIPE=legacy: the CLIP recipe of the earlier runs
# (CLIP/codaprompt). BACKBONE=in21k: the official ImageNet-21k ViT-B/16 instead of CLIP's (suffix _in21k).
# PROMPT=prefix (default with the official recipe): the official prompts (key/value prefixes); token: prompt tokens.
# With replay, MASK=1 masks the old classes in the loss on the current data, as CODA-Prompt does without replay; MASK=2
# (default with the official recipe) also masks the new classes in the loss on the replayed dreams (separated
# softmax). Each adds a suffix to the method's folder (_prefix; _mask or _sep).
# FIRST=full: the replayed patch-embedding map inverted at 14 x 14 for all of the first layer's steps instead of PMI's
# growth from 2 x 2, and started from its own fitted Gaussian with --init_cov (suffix _full; PMI with it is the control).
# KL=real (pmi_init_*): every channel's input statistics compared with the fitted ones, as in ResNet-32 (suffix _real).
# MAP=1 (pmi_init_*): the replayed map started from its fitted Gaussian too, with PMI's schedule unchanged (suffix _map):
# every inverted input starts from the real data; compare with the PMI runs as they are.
# SPACE=noise (pmi_init_*): the blocks with a fitted start inverted in the noise of their Gaussian instead of the input
# itself (inversion/dream_init.py, suffix _noise).
# Results: $BASE_PATH/<dataset>_order<ORDER_SEED>/<method>/seed_<seed>/results.json. Finished runs are skipped, and so
# are runs whose job is still running.

set -eo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

read -r -a DATASETS <<< "${DATASETS:-cifar cub}"
read -r -a METHODS <<< "${METHODS:-pmi_init_lcm}"
read -r -a SEEDS <<< "${SEEDS:-1993 1994 1995 1996 1997}"
ORDER_SEED="${ORDER_SEED-1993}"
RECIPE="${RECIPE:-official}"
BACKBONE="${BACKBONE:-clip}"
FIRST="${FIRST:-grow}"
KL="${KL:-pmi}"
MAP="${MAP:-0}"
SPACE="${SPACE:-input}"
RESULTS=/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/CLIP
case "$RECIPE" in
    official) PROMPT="${PROMPT:-prefix}"; MASK="${MASK:-2}"; BASE_PATH="${BASE_PATH:-$RESULTS/codaprompt_official}" ;;
    legacy)   PROMPT="${PROMPT:-token}"; MASK="${MASK:-0}"; BASE_PATH="${BASE_PATH:-$RESULTS/codaprompt}" ;;
    *) echo "RECIPE must be official or legacy"; exit 1 ;;
esac

N_RUNS=$(( ${#DATASETS[@]} * ${#METHODS[@]} * ${#SEEDS[@]} ))
if [[ "${COUNT_ONLY:-0}" == "1" ]]; then
    echo "$N_RUNS"
    exit 0
fi
IDX="${SLURM_ARRAY_TASK_ID:?Submit with scripts/codaprompt/submit_lcm_init.sh}"
if (( IDX >= N_RUNS )); then
    echo "Array index $IDX >= number of runs $N_RUNS; nothing to do."
    exit 0
fi
SEED="${SEEDS[$(( IDX % ${#SEEDS[@]} ))]}"
METHOD="${METHODS[$(( (IDX / ${#SEEDS[@]}) % ${#METHODS[@]} ))]}"
DATASET="${DATASETS[$(( IDX / (${#SEEDS[@]} * ${#METHODS[@]}) ))]}"
case "$DATASET" in
    cifar) CONFIG=cf100 ;;
    cub)   CONFIG=cub ;;
    domainnet) CONFIG=domainnet ;;
    *) echo "Unknown dataset '$DATASET' (cifar, cub or domainnet)"; exit 1 ;;
esac
case "$METHOD" in
    pmi_init_lcm|pmi_init_diag)
        CFG=./configs/codaprompt/${CONFIG}_inv.yaml; EXTRA=(--alpha_frob 0 --init_cov "${METHOD#pmi_init_}") ;;
    pmi)
        CFG=./configs/codaprompt/${CONFIG}_inv.yaml; EXTRA=(--alpha_frob 0) ;;
    coda)
        CFG=./configs/codaprompt/${CONFIG}.yaml; EXTRA=() ;;
    *)
        echo "Unknown method '$METHOD'"; exit 1 ;;
esac
SUFFIX=""
case "$PROMPT" in
    token) ;;
    prefix) EXTRA+=(--prompt_mode prefix); SUFFIX+="_prefix" ;;
    *) echo "PROMPT must be token or prefix"; exit 1 ;;
esac
case "$MASK" in
    0) ;;
    1) [[ "$METHOD" == coda ]] || { EXTRA+=(--mask_old 1); SUFFIX+="_mask"; } ;;
    2) [[ "$METHOD" == coda ]] || { EXTRA+=(--mask_old 2); SUFFIX+="_sep"; } ;;
    *) echo "MASK must be 0, 1 or 2"; exit 1 ;;
esac
EXTRA+=(--coda_recipe "$RECIPE")
case "$BACKBONE" in
    clip) ;;
    in21k) [[ "$RECIPE" == official ]] || { echo "BACKBONE=in21k needs RECIPE=official"; exit 1; }
           EXTRA+=(--coda_backbone in21k); SUFFIX+="_in21k" ;;
    *) echo "BACKBONE must be clip or in21k"; exit 1 ;;
esac
case "$FIRST" in
    grow) ;;
    full) [[ "$METHOD" == coda ]] || { EXTRA+=(--first_layer full); SUFFIX+="_full"; } ;;
    *) echo "FIRST must be grow or full"; exit 1 ;;
esac
case "$MAP" in
    0) ;;
    1) [[ "$METHOD" != pmi_init_* || "$FIRST" == full ]] || { EXTRA+=(--init_map); SUFFIX+="_map"; } ;;
    *) echo "MAP must be 0 or 1"; exit 1 ;;
esac
case "$SPACE" in
    input) ;;
    noise) [[ "$METHOD" != pmi_init_* ]] || { EXTRA+=(--inv_space noise); SUFFIX+="_noise"; } ;;
    *) echo "SPACE must be input or noise"; exit 1 ;;
esac
case "$KL" in
    pmi) ;;
    real) [[ "$METHOD" != pmi_init_* ]] || { EXTRA+=(--init_kl real); SUFFIX+="_real"; } ;;
    *) echo "KL must be pmi or real"; exit 1 ;;
esac
SETTING="$DATASET"
if [[ -n "$ORDER_SEED" ]]; then
    SETTING="${DATASET}_order$ORDER_SEED"
    EXTRA+=(--order_seed "$ORDER_SEED")
fi
TAG="$METHOD$SUFFIX"
RUN_PATH="$BASE_PATH/$SETTING/$TAG/seed_$SEED"
CMD="python3 -u main.py --config=$CFG --seed $SEED --prefix $TAG --local_path=$RUN_PATH ${EXTRA[*]}"
echo "[$IDX/$N_RUNS] CODA-Prompt ($RECIPE recipe) dataset=$DATASET method=$TAG seed=$SEED ${ORDER_SEED:+order_seed=$ORDER_SEED }-> $RUN_PATH"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "  $CMD"
    exit 0
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f main.py ]] || { echo "Submit from the CLIP code directory"; exit 1; }
if [[ -f "$RUN_PATH/results.json" ]]; then
    echo "Already finished: $RUN_PATH"
    exit 0
fi
# Never reuse a half-finished run directory, but leave one alone while the job that created it is still running.
if [[ -d "$RUN_PATH" ]]; then
    OWNER=$(sed -n 's/^host: .*job: \([^ ]*\).*/\1/p' "$RUN_PATH/run_info.txt" 2>/dev/null || true)
    if [[ -n "$OWNER" && "$OWNER" != "${SLURM_ARRAY_JOB_ID:-?}_${IDX}" ]] && squeue -h -j "$OWNER" 2>/dev/null | grep -q .; then
        echo "Run directory $RUN_PATH belongs to running job $OWNER; skipping."
        exit 0
    fi
    case "$RUN_PATH" in
        "$BASE_PATH"/*/seed_*) echo "Removing incomplete run directory $RUN_PATH"; rm -rf -- "$RUN_PATH" ;;
        *) echo "Refusing to remove unexpected path $RUN_PATH"; exit 1 ;;
    esac
fi
mkdir -p "$RUN_PATH"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate laplace_kernel_in_cl

{
    echo "date: $(date -Is)"
    echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-?}_${IDX}"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
    echo "cmd: $CMD"
} > "$RUN_PATH/run_info.txt"

python3 -u main.py \
    --config="$CFG" \
    --seed "$SEED" \
    --prefix "$TAG" \
    --local_path="$RUN_PATH" \
    "${EXTRA[@]}"

[[ -f "$RUN_PATH/results.json" ]] || { echo "Run ended without results.json"; exit 1; }
