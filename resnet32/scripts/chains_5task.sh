#!/bin/bash
#SBATCH --job-name=chains_5task
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#
# Sums of K Laplace chains in REMIX's likelihood term, ResNet-32, CIFAR-100 and TinyImageNet, 5 tasks. Same
# hyperparameters as scripts/task_cont_cifar100_5_task.sh and scripts/task_cont_tiny_5_task.sh; variants differ
# only in the correlation model and alpha_frob. Submit with scripts/submit_chains_5task.sh (resnet32 directory).
#
# Default: the 4-chain model only (VARIANTS=chains4). pmi and lcm can be added to VARIANTS.
# STAGE=tune   chains<K> runs every alpha_frob in ALPHA_GRID on the first seed; pmi and lcm run all seeds.
# STAGE=final  chains<K> runs its best alpha_frob (final accuracy on the first seed, tools/select_cov_config.py)
#              on the remaining seeds.
#
# Variants (parameters per layer for C = 64):
#   pmi        alpha_frob = 0, no correlation term                                       0
#   lcm        REMIX, one chain; alpha_frob of the 5-task scripts (0.05 CIFAR-100, 0.1 Tiny)  192
#   chains<K>  sum of K chains, CHAIN_ORDER=own (default): an ordering per chain, (2K+1)C   320 / 448 / 576 / 704
#              CHAIN_ORDER=shared: one ordering, a decay scale per chain, (K+2)C+K-1        257 / 322 / 387 / 452
#              (K = 2 / 3 / 4 / 5)

set -eo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

STAGE="${STAGE:-tune}"
DATASETS="${DATASETS:-cifar100 tiny}"
VARIANTS="${VARIANTS:-chains4}"
SEEDS="${SEEDS:-1 2 3}"
ALPHA_GRID="${ALPHA_GRID:-0.01 0.05 0.1 0.25 0.5 1.0}"
CHAIN_ORDER="${CHAIN_ORDER:-own}"
SELECT_METRIC="${SELECT_METRIC:-final}"
BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/chains_5task}"
CODE_DIR="${CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
CONDA_ENV="${CONDA_ENV-laplace_kernel_in_cl}"   # activated in the job; CONDA_ENV= keeps the current environment

grid_of() {
    case "$1" in
        chains*) echo "$ALPHA_GRID" ;;
    esac
}

read -r -a DS <<< "$DATASETS"
read -r -a VS <<< "$VARIANTS"
read -r -a SS <<< "$SEEDS"
TUNE_SEED="${SS[0]}"

# One entry per run: "dataset variant alpha seed" ('-': none; 'best': selected when the job starts).
PLAN=()
for ds in "${DS[@]}"; do
    for v in "${VS[@]}"; do
        read -r -a GRID <<< "$(grid_of "$v")"
        case "$STAGE" in
            tune)
                if (( ${#GRID[@]} )); then
                    for h in "${GRID[@]}"; do PLAN+=("$ds $v $h $TUNE_SEED"); done
                else
                    for s in "${SS[@]}"; do PLAN+=("$ds $v - $s"); done
                fi ;;
            final)
                if (( ${#GRID[@]} )); then
                    for s in "${SS[@]:1}"; do PLAN+=("$ds $v best $s"); done
                fi ;;
            *) echo "STAGE must be 'tune' or 'final'"; exit 1 ;;
        esac
    done
done
N_RUNS=${#PLAN[@]}
if [[ "${COUNT_ONLY:-0}" == "1" ]]; then
    echo "$N_RUNS"
    exit 0
fi
if [[ "${LIST_ONLY:-0}" == "1" ]]; then
    for i in "${!PLAN[@]}"; do echo "    $i: ${PLAN[$i]}"; done
    exit 0
fi

dataset_settings() {   # settings of the 5-task scripts, and where the runs of this dataset go
    case "$1" in
        cifar100)
            dataset='seq_cifar100'
            data_path='/raid/NFS_SHARE/datasets'
            class_order_file='./class_order_cifar100.txt'
            gen_batch_size=4000
            default_alpha=0.05 ;;
        tiny)
            dataset='seq_tinyimagenet'
            data_path='/raid/NFS_SHARE/datasets/tiny-imagenet-200'
            class_order_file='./class_order_tiny_imgenet.txt'
            gen_batch_size=1000
            default_alpha=0.1 ;;
        *) echo "Unknown dataset '$1' (use cifar100 or tiny)"; exit 1 ;;
    esac
    ALPHA_RUN="${ALPHA:-$default_alpha}"
    SETTING_PATH="$BASE_PATH/${1}_5task"
}

tag_of() {   # run directory name of (variant, alpha)
    case "$1" in
        pmi)     echo "pmi" ;;
        lcm)     echo "lcm_a${ALPHA_RUN}" ;;
        chains*) echo "${1}-${CHAIN_ORDER}_a${2}" ;;
        *)       echo "Unknown variant '$1'" >&2; return 1 ;;
    esac
}

select_hparam() {   # best alpha of chains variant $1 for the current dataset; fails while tuning runs are missing
    local grid cands=() h best
    read -r -a grid <<< "$(grid_of "$1")"
    for h in "${grid[@]}"; do cands+=("$(tag_of "$1" "$h")"); done
    best=$(python3 "$CODE_DIR/tools/select_cov_config.py" --root "$SETTING_PATH" --seed "$TUNE_SEED" \
               --metric "$SELECT_METRIC" --tags "${cands[@]}") || return 1
    echo "${grid[$best]}"
}

cd "$CODE_DIR"
if [[ -n "${CONDA_ENV:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi

# SELECT_ONLY=1: print the alpha each chains variant will use in the final stage; exit 1 if tuning runs are missing.
if [[ "${SELECT_ONLY:-0}" == "1" ]]; then
    status=0
    for ds in "${DS[@]}"; do
        dataset_settings "$ds"
        for v in "${VS[@]}"; do
            [[ -n "$(grid_of "$v")" ]] || continue
            if h=$(select_hparam "$v"); then
                echo "  $ds $v: alpha_frob $h"
            else
                status=1
            fi
        done
    done
    exit "$status"
fi

IDX="${SLURM_ARRAY_TASK_ID:?Run as a SLURM array job (see scripts/submit_chains_5task.sh)}"
if (( IDX >= N_RUNS )); then
    echo "Array index $IDX >= number of runs $N_RUNS; nothing to do."
    exit 0
fi
read -r DATASET VARIANT HPARAM SEED <<< "${PLAN[$IDX]}"
dataset_settings "$DATASET"

if [[ "$HPARAM" == best ]]; then
    if ! HPARAM=$(select_hparam "$VARIANT"); then
        echo "Cannot select the $VARIANT configuration (tuning runs above are missing)."
        [[ "${DRY_RUN:-0}" == "1" ]] && exit 0
        exit 1
    fi
    echo "Selected $VARIANT alpha_frob $HPARAM (best $SELECT_METRIC accuracy on seed $TUNE_SEED among: $(grid_of "$VARIANT"))"
fi

case "$VARIANT" in
    pmi)     COV=(--alpha_frob 0) ;;
    lcm)     COV=(--alpha_frob "$ALPHA_RUN" --cov_type lcm) ;;
    chains*) COV=(--alpha_frob "$HPARAM" --cov_type chains --cov_chains "${VARIANT#chains}"
                  --cov_chain_order "$CHAIN_ORDER") ;;
    *) echo "Unknown variant '$VARIANT'"; exit 1 ;;
esac
TAG="$(tag_of "$VARIANT" "$HPARAM")"
RUN_PATH="$SETTING_PATH/$TAG/seed_$SEED"
echo "[$STAGE $IDX/$N_RUNS] dataset=$DATASET variant=$VARIANT alpha=$HPARAM seed=$SEED -> $RUN_PATH"

ARGS=(
    --local_path="$RUN_PATH"
    --dataset="$dataset"
    --data_path="$data_path"
    --use_cuda=1
    --max_task=-1
    --save_ckpt=1
    --seed="$SEED"
    --init_split=0
    --tasks=5
    --class_order_file="$class_order_file"
    --batch_size=128
    --base_lr=0.1
    --lr_factor=0.1
    --lrs='1e-1,5e-2,0,0,5e-3'
    --momentum=0.9
    --weight_decay=0.0005
    --milestones='80,120'
    --finetuning_epochs=40
    --finetuning_lr=0.005
    --max_epochs=200
    --epochs='20,20,0,0,120'
    --lambda_ce=0.75
    --lambda_hkd=0.15
    --lambda_rkd=0.5
    --lambda_ft=1.5
    --lambda_fkd=0
    --ce_mode='local'
    --init_samples=6000
    --per_task_samples=5000
    --gen_batch_size="$gen_batch_size"
    --use_unslt=0
    --feat_type='cont'
    --act='leaky'
    --save_data=0
    --cont_lr=1e-2
    --cont_epoch=200
    --cont_blocks=2
    --cont_step=40
    --cont_rslt=0.5
    --cont_temp=1.0
    --inversion_lr=0.8
    --train_steps=50
    --tune_steps=160
    --tune_lr=0.4
    --alpha_pr=0.0
    --alpha_rf=0.25
    --rf_factor=20.0
    --layer_wise=1
    --layer_batch=4000
    --boost_factor=1
    --search_param=0
    --inv_milestones='80,120'
    --inv_lr_rate=0.5
    --inv_warmup=5
)
[[ "${SAVE_PSEUDO:-0}" == "1" ]] && ARGS+=(--save_pseudo_samples)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "  python3 -u main_cov_ablation.py ${COV[*]} --local_path=$RUN_PATH --dataset=$dataset --seed=$SEED --tasks=5 --gen_batch_size=$gen_batch_size ..."
    exit 0
fi

if [[ -f "$RUN_PATH/accs.pkl" ]]; then
    echo "Already finished ($RUN_PATH/accs.pkl); skipping."
    exit 0
fi
# Never reuse a half-finished run directory (stale buffers / stats would leak into the new run).
if [[ -d "$RUN_PATH" ]]; then
    case "$RUN_PATH" in
        "$BASE_PATH"/*/seed_*) echo "Removing incomplete run directory $RUN_PATH"; rm -rf -- "$RUN_PATH" ;;
        *) echo "Refusing to remove unexpected path $RUN_PATH"; exit 1 ;;
    esac
fi
mkdir -p "$RUN_PATH"

{
    echo "date: $(date -Is)"
    echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-?}_${IDX}  stage: $STAGE"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
    echo "cmd: python3 -u main_cov_ablation.py ${COV[*]} ${ARGS[*]}"
} > "$RUN_PATH/run_info.txt"

python3 -u main_cov_ablation.py "${COV[@]}" "${ARGS[@]}"

[[ -f "$RUN_PATH/accs.pkl" ]] || { echo "Run ended without accs.pkl"; exit 1; }
