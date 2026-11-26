#!/bin/bash
# Summaries of all rebuttal runs in one folder (default ~/REMIX_rebuttal_results). Run from anywhere:
#   bash collect_rebuttal_results.sh
# One line per summary is printed (ok / FAILED); each summary's console output is kept as <name>.txt next to it.

set -uo pipefail

R="${RESULTS_ROOT:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning}"
OUT="${OUT:-$HOME/REMIX_rebuttal_results}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLIP_DIR="$REPO/clip"; [[ -d "$CLIP_DIR" ]] || CLIP_DIR="$REPO/CLIP"
mkdir -p "$OUT"

if command -v conda >/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate laplace_kernel_in_cl
fi

run() {   # run <name> <command...>: console output to $OUT/<name>.txt
    local name="$1"; shift
    if "$@" > "$OUT/$name.txt" 2>&1; then echo "ok      $name"; else echo "FAILED  $name (see $OUT/$name.txt)"; fi
}

cd "$REPO/resnet32"
run cov_ablation python3 tools/collect_cov_ablation.py --root "$R/cov_ablation" --seeds all --out "$OUT/cov_ablation_summary"
run heldout_likelihood python3 tools/collect_heldout_likelihood.py --root "$R/cov_ablation/heldout_likelihood" \
    --out "$OUT/heldout_likelihood"
for v in chains 5task; do   # held-out likelihood with the chain models: 10-task backbones, 5-task backbones
    [[ -d "$R/cov_ablation/heldout_likelihood_$v/parts" ]] && run "heldout_likelihood_$v" \
        python3 tools/collect_heldout_likelihood.py --root "$R/cov_ablation/heldout_likelihood_$v" \
        --out "$OUT/heldout_likelihood_$v"
done
run cov_error python3 tools/cov_error.py --summarize --out_dir "$R/cov_ablation/cov_error"
[[ -f "$R/cov_ablation/cov_error/cov_error.md" ]] && cp "$R/cov_ablation/cov_error/cov_error.md" "$OUT/"
run per_seed python3 tools/compare_paper_runs.py --paper_root "$R/cifar_10x10" \
    --ablation_root "$R/cov_ablation/cifar100_10task" --tags pmi diag_a0.5 lowrank2_a0.5 blockdiag8_a0.5 \
    sparse2_a0.5 shrinkage-0.3_a0.5 lcm-fixed_a0.5 lcm_a0.5 classcond-diag_a0.5 classcond-lcm_a0.5 \
    classcond-ema0.2-lcm_a0.5 classcond-ema0.5-lcm_a0.5
run class_cond_drift python3 - "$R/cov_ablation/cifar100_10task" <<'PY'
# How far the old classes' means moved when re-estimated from replayed samples (class-conditional runs with refresh)
import glob, json, os, sys
import numpy as np
rows = []
for log in sorted(glob.glob(os.path.join(sys.argv[1], 'classcond-ema*', 'seed_*', 'class_cond_log.jsonl'))):
    run = os.path.relpath(os.path.dirname(log), sys.argv[1])
    for rec in (json.loads(line) for line in open(log) if line.strip()):
        shifts = [l['old_mean_shift'] for l in rec['layers'] if 'old_mean_shift' in l]
        if shifts:
            rows.append((run, rec['classes'][0], float(np.mean(shifts))))
if not rows:
    sys.exit('no class_cond_log.jsonl with refreshed classes found')
print('run | first new class | mean relative shift of the old class means')
for run, cls, shift in rows:
    print('{} | {} | {:.4f}'.format(run, cls, shift))
PY
cd "$CLIP_DIR"
run clip_moe_adapter python3 tools/collect_rebuttal.py --root "$R/CLIP/moe_adapter/rebuttal" --out "$OUT/rebuttal_summary"
run codaprompt env SUMMARY=1 BASE_PATH="$R/CLIP/codaprompt" bash scripts/codaprompt/remix_final.sh
for f in "$R"/nll_scaling/*.md "$R"/nll_scaling/*.csv "$R"/nll_scaling/*.png; do
    [[ -f "$f" ]] && cp "$f" "$OUT/nll_scaling_$(basename "$f")"
done
ls "$OUT"/nll_scaling_* >/dev/null 2>&1 && echo "ok      nll_scaling" || echo "FAILED  nll_scaling (nothing in $R/nll_scaling)"

echo "All summaries are in $OUT"
