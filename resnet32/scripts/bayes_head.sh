#!/bin/bash
#SBATCH --job-name=bayes_head
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation/logs/%x_%A_%a.out
#
# Bayesian heads (nearest mean, LDA, Mahalanobis, QDA; diagonal / LCM / low-rank / full class covariances) on the
# saved checkpoints of finished CIFAR-100 10-task runs, against each run's trained linear head (tools/bayes_head.py).
# The runs are only read. One array task per (variant, seed); run from the resnet32 directory:
#   sbatch --array=0-9 scripts/bayes_head.sh                                    # pmi and lcm_a0.5, seeds 1-5
#   TAGS="pmi diag_a0.5 lcm_a0.5" sbatch --array=0-14 scripts/bayes_head.sh
#   RUNS_PATH=<BASE_PATH>/cifar100_10task OUT_PATH=<dir> TAGS=... SEEDS=... sbatch --array=... scripts/bayes_head.sh
# Extra arguments go to tools/bayes_head.py (e.g. --lcm_epochs 1000; the AdaGauss adapter is on by default,
# --adapter_epochs 0 turns it off, --adapter_mode code trains it exactly as AdaGauss's code, --adapter_residual 1 is
# the residual variant; --flip_stats 0 and --targets turn off the flipped copies and the structured shrinkage; the
# matrix-free families mf-diag, mf-lcm and mf-lowrank are on by default, --mf_families with no value turns them off,
# --mf_order raster starts new LCMs from the raster order instead of the greedy correlation chain).
# Use a new OUT_PATH for other arguments: finished seeds are skipped. Summary once all have finished:
#   python3 tools/bayes_head.py --summarize --root <OUT_PATH>

set -eo pipefail
TAGS="${TAGS:-pmi lcm_a0.5}"
SEEDS="${SEEDS:-1 2 3 4 5}"
RUNS_PATH="${RUNS_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation/cifar100_10task}"
OUT_PATH="${OUT_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/bayes_head/cifar100_10task}"
CODE_DIR="${CODE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
CONDA_ENV="${CONDA_ENV-laplace_kernel_in_cl}"   # activated in the job; CONDA_ENV= keeps the current environment

read -r -a TS <<< "$TAGS"
read -r -a SS <<< "$SEEDS"
N_RUNS=$(( ${#TS[@]} * ${#SS[@]} ))
IDX="${SLURM_ARRAY_TASK_ID:?Run as an array job: sbatch --array=0-$((N_RUNS - 1)) scripts/bayes_head.sh}"
if (( IDX >= N_RUNS )); then
    echo "Array index $IDX >= number of runs $N_RUNS; nothing to do."
    exit 0
fi
TAG="${TS[$((IDX / ${#SS[@]}))]}"
SEED="${SS[$((IDX % ${#SS[@]}))]}"
RUN="$RUNS_PATH/$TAG/seed_$SEED"
OUT="$OUT_PATH/$TAG"
echo "[$IDX/$N_RUNS] $RUN -> $OUT/bayes_head_seed_$SEED.json"
[[ -f "$RUN/accs.pkl" ]] || { echo "Run not finished ($RUN/accs.pkl missing)"; exit 1; }
if [[ -f "$OUT/bayes_head_seed_$SEED.json" && "${FORCE:-0}" != "1" ]]; then
    echo "Already done (FORCE=1 recomputes)."
    exit 0
fi

cd "$CODE_DIR"
if [[ -n "${CONDA_ENV:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi
python3 -u tools/bayes_head.py --run_dir "$RUN" --seed "$SEED" --out_dir "$OUT" \
    --data_path /raid/NFS_SHARE/datasets --class_order_file ./class_order_cifar100.txt "$@"
