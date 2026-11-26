#!/bin/bash
#SBATCH --job-name=lcm_init
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation/logs/%x_%A_%a.out
#
# PMI with its layer-wise inversion started from the LCM fitted to the real block inputs (--init_cov lcm,
# continual_runner/dream_init.py; alpha_frob = 0) on the Table 1 settings, with the hyperparameters of
# scripts/task_cont_{cifar100,tiny}_{5,10,20}_task.sh. One array task = one (setting, seed) run; submit with
# scripts/submit_lcm_init.sh. Results go to $BASE_PATH/<dataset>_<tasks>task/<tag>/seed_<seed>/accs.pkl, the layout
# of the covariance ablation (CIFAR-100 10 tasks is already there), so tools/collect_cov_ablation.py reads them.
# VARIANT=pmi_init_lcm (default), pmi_init_diag or pmi (alpha_frob = 0, PMI's own initialisation).
# SPACE=noise (pmi_init_*): the inputs with a fitted start inverted in the noise of their Gaussian instead of the input
# itself (--inv_space noise, continual_runner/dream_init.py; tag suffix -noise).

set -eo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

SETTINGS="${SETTINGS:-cifar100:5 cifar100:20 tiny:5 tiny:10 tiny:20}"   # <dataset>:<tasks>
SEEDS="${SEEDS:-1 2 3 4 5}"
VARIANT="${VARIANT:-pmi_init_lcm}"
SPACE="${SPACE:-input}"
EXTRA_ARGS="${EXTRA_ARGS:-}"   # appended to the training arguments (later values win)
BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation}"
CODE_DIR="${CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
CONDA_ENV="${CONDA_ENV-laplace_kernel_in_cl}"

read -r -a ST <<< "$SETTINGS"
read -r -a SS <<< "$SEEDS"
PLAN=()
for st in "${ST[@]}"; do
    for s in "${SS[@]}"; do PLAN+=("${st%%:*} ${st##*:} $s"); done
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

IDX="${SLURM_ARRAY_TASK_ID:?Run as a SLURM array job (see scripts/submit_lcm_init.sh)}"
if (( IDX >= N_RUNS )); then
    echo "Array index $IDX >= number of runs $N_RUNS; nothing to do."
    exit 0
fi
read -r DATASET TASKS SEED <<< "${PLAN[$IDX]}"

case "$DATASET" in
    cifar100) dataset='seq_cifar100'; data_path='/raid/NFS_SHARE/datasets'
              class_order_file='./class_order_cifar100.txt'; gen_batch_size=4000 ;;
    tiny)     dataset='seq_tinyimagenet'; data_path='/raid/NFS_SHARE/datasets/tiny-imagenet-200'
              class_order_file='./class_order_tiny_imgenet.txt'; gen_batch_size=1000 ;;
    *) echo "Unknown dataset '$DATASET' (cifar100 or tiny)"; exit 1 ;;
esac
case "$DATASET:$TASKS" in   # the differences between the six task_cont_* scripts
    cifar100:5)  lrs='1e-1,5e-2,0,0,5e-3'; lambda_ft=1.5; init_samples=6000; per_task_samples=5000 ;;
    cifar100:10) lrs='1e-1,5e-2,0,0,1e-2'; lambda_ft=1.5; init_samples=3000; per_task_samples=2000 ;;
    cifar100:20) lrs='1e-1,5e-2,0,0,1e-2'; lambda_ft=1.0; init_samples=2000; per_task_samples=1000 ;;
    tiny:5)      lrs='1e-1,5e-2,0,0,5e-3'; lambda_ft=1.5; init_samples=6000; per_task_samples=5000 ;;
    tiny:10)     lrs='1e-1,5e-2,0,0,5e-3'; lambda_ft=1.5; init_samples=3000; per_task_samples=2000 ;;
    tiny:20)     lrs='1e-1,5e-2,0,0,5e-3'; lambda_ft=1.0; init_samples=2000; per_task_samples=1000 ;;
    *) echo "Unknown setting '$DATASET:$TASKS' (5, 10 or 20 tasks)"; exit 1 ;;
esac
case "$VARIANT" in
    pmi_init_lcm|pmi_init_diag) COV=(--alpha_frob 0 --init_cov "${VARIANT#pmi_init_}"); TAG="pmi-init-${VARIANT#pmi_init_}" ;;
    pmi)                        COV=(--alpha_frob 0); TAG="pmi" ;;
    *) echo "Unknown variant '$VARIANT'"; exit 1 ;;
esac
case "$SPACE" in
    input) ;;
    noise) [[ "$VARIANT" != pmi_init_* ]] || { COV+=(--inv_space noise); TAG+="-noise"; } ;;
    *) echo "SPACE must be input or noise"; exit 1 ;;
esac
RUN_PATH="$BASE_PATH/${DATASET}_${TASKS}task/$TAG/seed_$SEED"
echo "[lcm_init $IDX/$N_RUNS] dataset=${DATASET}_${TASKS}task variant=$VARIANT hparam=- seed=$SEED -> $RUN_PATH"

ARGS=(
    --local_path="$RUN_PATH"
    --dataset="$dataset"
    --data_path="$data_path"
    --use_cuda=1
    --max_task=-1
    --save_ckpt=1
    --seed="$SEED"
    --init_split=0
    --tasks="$TASKS"
    --class_order_file="$class_order_file"
    --batch_size=128
    --base_lr=0.1
    --lr_factor=0.1
    --lrs="$lrs"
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
    --lambda_ft="$lambda_ft"
    --lambda_fkd=0
    --ce_mode='local'
    --init_samples="$init_samples"
    --per_task_samples="$per_task_samples"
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
read -r -a EXTRA <<< "$EXTRA_ARGS"
ARGS+=("${EXTRA[@]}")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "  python3 -u main_cov_ablation.py ${COV[*]} ${ARGS[*]}"
    exit 0
fi

if [[ -f "$RUN_PATH/accs.pkl" ]]; then
    echo "Already finished ($RUN_PATH/accs.pkl); skipping."
    exit 0
fi
# Never reuse a half-finished run directory, but leave one alone while the job that created it is still running.
if [[ -d "$RUN_PATH" ]]; then
    OWNER=$(sed -n 's/^host: .*job: \([^ ]*\).*/\1/p' "$RUN_PATH/run_info.txt" 2>/dev/null)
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

cd "$CODE_DIR"
if [[ -n "${CONDA_ENV:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi
{
    echo "date: $(date -Is)"
    echo "host: $(hostname)  job: ${SLURM_ARRAY_JOB_ID:-?}_${IDX}  stage: lcm_init"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
    echo "cmd: python3 -u main_cov_ablation.py ${COV[*]} ${ARGS[*]}"
} > "$RUN_PATH/run_info.txt"

python3 -u main_cov_ablation.py "${COV[@]}" "${ARGS[@]}"

[[ -f "$RUN_PATH/accs.pkl" ]] || { echo "Run ended without accs.pkl"; exit 1; }
