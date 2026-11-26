import torch
import torch.optim as optim
import torch.nn.functional as F
import os, glob, csv
import math
import random

from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights
from PIL import Image
from utils import *
from lcm import LCM

# Figure 10 on held-out images: the LCM and the diagonal Gaussian are fitted exactly as in
# calculate_likelihood.py, and every epoch the log-likelihood is also evaluated on images not used for fitting.
# Test images: the ImageNet validation images of the 4 classes (TEST_SET=val, the default when found),
# or 20% of each class's training images (TEST_SET=holdout). Dimensions that are constant on the fitting
# images are dropped from both models.

torch.manual_seed(1)
random.seed(1)

os.environ["TMPDIR"] = "/tmp"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_WNIDS = [
    "n02113978", # Dog
    "n04285008", # Cars
    "n01882714", # Koala
    "n03457902"  # Greenhouse
]

IMAGENET_ROOT = os.environ.get("IMAGENET_ROOT", "/raid/NFS_SHARE/datasets/ImageNet")
TRAIN_DIR = os.path.join(IMAGENET_ROOT, "ILSVRC/Data/CLS-LOC/train")
VAL_DIR = os.path.join(IMAGENET_ROOT, "ILSVRC/Data/CLS-LOC/val")
TEST_SET = os.environ.get("TEST_SET", "auto")
HOLDOUT_FRAC = 0.2
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
LCM_EPOCHS = 200
BATCH_SIZE_FIT = 128
EVAL_BATCH = 256
TXT_PATH = "./log_likelihood_values_vit_4_classes_test.txt"
SUMMARY_PATH = "./test_summary_vit.txt"
LCM_PATH = "./lcm_vit_4_classes_test.pth"

print(f"Running LCM fitting and held-out log-likelihood analysis for ViT on 4 classes on: {DEVICE}")


def val_paths():
    in_dirs = {w: sorted(glob.glob(os.path.join(VAL_DIR, w, "*.JPEG"))) for w in TARGET_WNIDS}
    if all(in_dirs.values()):
        return [p for w in TARGET_WNIDS for p in in_dirs[w]]
    solution = os.path.join(IMAGENET_ROOT, "LOC_val_solution.csv")
    if os.path.isfile(solution):
        with open(solution) as f:
            ids = [r["ImageId"] for r in csv.DictReader(f) if r["PredictionString"].split()[0] in TARGET_WNIDS]
        paths = sorted(os.path.join(VAL_DIR, i + ".JPEG") for i in ids)
        if paths and all(os.path.isfile(p) for p in paths):
            return paths
    return None


train_by_class = {w: sorted(glob.glob(os.path.join(TRAIN_DIR, w, "*.JPEG"))) for w in TARGET_WNIDS}
test_paths = val_paths() if TEST_SET in ("auto", "val") else None
if test_paths is None and TEST_SET == "val":
    raise SystemExit(f"No validation images of the 4 classes found under {VAL_DIR}; run with TEST_SET=holdout")
if test_paths is not None:
    test_set = "val"
    fit_paths = [p for w in TARGET_WNIDS for p in train_by_class[w]]
else:
    test_set = "holdout"
    fit_paths, test_paths = [], []
    for w in TARGET_WNIDS:
        paths = train_by_class[w][:]
        random.shuffle(paths)
        k = round(HOLDOUT_FRAC * len(paths))
        test_paths += paths[:k]
        fit_paths += paths[k:]
random.shuffle(fit_paths)
print(f"Test set: {test_set} | fitting images: {len(fit_paths)} | test images: {len(test_paths)}")

# ============================================================
# MODEL & HOOKS
# ============================================================
model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).to(DEVICE)
model.eval()

for module in model.modules():
    if hasattr(module, 'inplace'):
        module.inplace = False

for p in model.parameters():
    p.requires_grad = False

class FeatureHook:
    def __init__(self, module):
        self.features = None
        module.register_forward_hook(self.hook_fn)
    def hook_fn(self, module, inp, out):
        # ViT output is (B, 197, 768). Drop CLS token and mean-pool the patch tokens to (B, 768).
        self.features = out[:, 1:, :].mean(dim=1).clone()

target_blocks = [_ for _ in range(12)]
hooks_lcm = {f"block{i}": FeatureHook(model.encoder.layers[i]) for i in target_blocks}
LAYERS = list(hooks_lcm.keys())

with torch.no_grad():
    dummy = torch.randn(1, 3, 224, 224).to(DEVICE)
    model(dummy)

transform_target = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(*STATS)
])

class MultiClassDataset(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        return self.transform(Image.open(self.paths[idx]).convert('RGB'))


def extract(paths):
    loader = torch.utils.data.DataLoader(MultiClassDataset(paths, transform_target), batch_size=64,
                                         shuffle=False, num_workers=4)
    feats = {l: [] for l in LAYERS}
    with torch.no_grad():
        for x in loader:
            model(x.to(DEVICE))
            for l in LAYERS:
                feats[l].append(hooks_lcm[l].features.cpu())
    return {l: torch.cat(feats[l], dim=0) for l in LAYERS}


print("Extracting feature representations...")
fit_f = extract(fit_paths)
test_f = extract(test_paths)

dropped = {}
for l in LAYERS:
    keep = fit_f[l].var(0, unbiased=False) > 1e-12
    dropped[l] = int((~keep).sum())
    if dropped[l]:
        fit_f[l] = fit_f[l][:, keep]
        test_f[l] = test_f[l][:, keep]
layer_dims = {l: fit_f[l].size(1) for l in LAYERS}
print("Constant dimensions dropped: " + ", ".join(f"{l} {dropped[l]}" for l in LAYERS))

target_means_lcm = {l: fit_f[l].mean(0).to(DEVICE) for l in LAYERS}
target_vars_lcm = {l: fit_f[l].var(0, unbiased=False).to(DEVICE) for l in LAYERS}
lcms = {l: LCM(layer_dims[l]).to(DEVICE) for l in LAYERS}
for l in LAYERS:
    lcms[l].mu = target_means_lcm[l].unsqueeze(0)

extracted_features_gpu = {l: fit_f[l].to(DEVICE) for l in LAYERS}
del fit_f


def mean_ll(fn, x):
    total = 0.0
    with torch.no_grad():
        for s in range(0, x.size(0), EVAL_BATCH):
            xb = x[s:s + EVAL_BATCH].to(DEVICE)
            total += fn(xb).item() * xb.size(0)
    return total / x.size(0)


base_test = {l: mean_ll(lambda xb, l=l: baseline_diagonal_ll(xb, target_means_lcm[l], target_vars_lcm[l]), test_f[l])
             for l in LAYERS}

hist_lcm_ll = {l: [] for l in LAYERS}
hist_base_ll = {l: [] for l in LAYERS}
hist_lcm_test = {l: [] for l in LAYERS}

print(f"\n--- LCM training (epochs: {LCM_EPOCHS}) ---")

def get_layer_lr_multiplier(layer_name):
    block_idx = int(layer_name.replace('block', ''))
    return 1.0 + (24.0 * ((11 - block_idx) / 11.0))

opts = {}
for l in LAYERS:
    mult = get_layer_lr_multiplier(l)
    opts[l] = optim.Adam([
        {'params': lcms[l].u_raw, 'lr': 1e-2 * mult},
        {'params': lcms[l].w, 'lr': 1e-2 * mult},
        {'params': lcms[l].a, 'lr': 0.12 * mult},
    ], betas=(0.9, 0.999))

num_samples = extracted_features_gpu['block0'].size(0)
batches_per_epoch = math.ceil(num_samples / BATCH_SIZE_FIT)
TOTAL_STEPS = LCM_EPOCHS * batches_per_epoch

def lr_lambda(step):
    t = step / TOTAL_STEPS
    if t < 0.4:
        return 1.0
    else:
        decay_progress = (t - 0.4) / 0.6
        return 0.5 * (1.0 + math.cos(math.pi * decay_progress))

schedulers = {l: optim.lr_scheduler.LambdaLR(opts[l], lr_lambda) for l in LAYERS}

for epoch in range(LCM_EPOCHS):
    epoch_lcm_ll = {l: 0.0 for l in LAYERS}
    epoch_base_ll = {l: 0.0 for l in LAYERS}
    batches = 0

    indices = torch.randperm(num_samples)

    for start_idx in range(0, num_samples, BATCH_SIZE_FIT):
        batch_idx = indices[start_idx:start_idx + BATCH_SIZE_FIT]

        for l in LAYERS:
            f = extracted_features_gpu[l][batch_idx]
            V_feat = f - lcms[l].mu
            D = layer_dims[l]

            opts[l].zero_grad()
            u = F.softplus(lcms[l].u_raw) + 1e-5
            frob = frobenius_dist_reduced(u, lcms[l].a, lcms[l].w, V_feat)
            loss = frob / D
            loss.backward()
            opts[l].step()
            schedulers[l].step()

            with torch.no_grad():
                epoch_lcm_ll[l] += lcms[l].log_likelihood(f).item()
                epoch_base_ll[l] += baseline_diagonal_ll(f, target_means_lcm[l], target_vars_lcm[l]).item()

        batches += 1

    for l in LAYERS:
        hist_lcm_ll[l].append(epoch_lcm_ll[l] / batches)
        hist_base_ll[l].append(epoch_base_ll[l] / batches)
        hist_lcm_test[l].append(mean_ll(lcms[l].log_likelihood, test_f[l]))

    msg = f"Ep {epoch+1:3d}/{LCM_EPOCHS} | "
    msg += f"B0: test LCM {hist_lcm_test['block0'][-1]:,.1f} | B11: test LCM {hist_lcm_test['block11'][-1]:,.1f}"
    msg += f" | B0: test Base {base_test['block0']:,.1f} | B11: test Base {base_test['block11']:,.1f}"
    print(msg)

torch.save({'state': {l: lcms[l].state_dict() for l in LAYERS}, 'mu': target_means_lcm}, LCM_PATH)

with open(TXT_PATH, "w") as f:
    f.write(f"# test_set={test_set} n_fit={num_samples} n_test={test_f['block0'].size(0)} "
            + " ".join(f"D_{l}={layer_dims[l]} dropped_{l}={dropped[l]}" for l in LAYERS) + "\n")
    header = ["Epoch"]
    for l in LAYERS:
        header.extend([f"{l}_Baseline", f"{l}_LCM", f"{l}_Baseline_test", f"{l}_LCM_test"])
    f.write("\t".join(header) + "\n")
    for epoch in range(LCM_EPOCHS):
        row = [str(epoch + 1)]
        for l in LAYERS:
            row.extend([f"{hist_base_ll[l][epoch]:.2f}", f"{hist_lcm_ll[l][epoch]:.2f}",
                        f"{base_test[l]:.2f}", f"{hist_lcm_test[l][epoch]:.2f}"])
        f.write("\t".join(row) + "\n")

with open(SUMMARY_PATH, "w") as f:
    f.write(f"Test set: {test_set}, {num_samples} fitting images, {test_f['block0'].size(0)} test images\n")
    f.write("block\tD\tdiag_test\tLCM_test\tLCM_minus_diag\tper_dim\n")
    for l in LAYERS:
        d = hist_lcm_test[l][-1] - base_test[l]
        f.write(f"{l}\t{layer_dims[l]}\t{base_test[l]:.2f}\t{hist_lcm_test[l][-1]:.2f}\t{d:+.2f}\t{d/layer_dims[l]:+.5f}\n")
print(open(SUMMARY_PATH).read())
print(f"Values saved to {TXT_PATH}")
