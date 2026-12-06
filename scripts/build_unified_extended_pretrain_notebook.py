#!/usr/bin/env python3
"""Generate the Zero-Leakage Extended Unified Gated CNN Pre-Training Notebook.

Generates:
- notebooks/16_Unified_Gated_CNN_Extended_Pretraining.ipynb
- kaggle_extended/16_Unified_Gated_CNN_Extended_Pretraining.ipynb

Key Fixes & Features:
- Clean manifest-driven data loading (NO os.walk mixing, NO fuzzy resolve_plantdoc_class)
- Exact 28-class PLANTDOC_TO_PV_MAP matching data/manifests/plantdoc_to_plantvillage_map.csv
- Zero-leakage PlantDoc 4-way split (Train 70% / Val 15% / Calib 15% / Quarantine) with seed=42
- Locked blind holdouts: PlantDoc/test (n=236) and PlantVillage/test (n=10,709) never touched during training/selection
- Clean initialization from convnext_tiny_best.pt (layer_scale folded into pwconv2; NO poisoned warm-starts)
- SpatialSaliencyGating with init_gate_bias=2.0 restored after _init_weights (~0.88 initial gate)
- Multi-task loss: L_disease(ls=0.05) + 0.35*L_crop + 0.10*D_KL(P_crop||sum_d P_d) + 0.06*L_mask + 0.08*EnergyMarginLoss
- Real Outlier Exposure (85 non-plant CIFAR-100 train classes excluding 15 flora/produce classes, with disjoint synthetic fallback) and m_in=-7.0, m_out=-2.0
- Differential LR (backbone=5e-5, heads/gating/GRN=3e-4), 1-epoch linear warmup + CosineAnnealingLR (18 epochs)
- Single final blind evaluation pass exporting raw Val/Calib/Test/per-suite OOD logits for exact offline calibration & ONNX parity
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "16_Unified_Gated_CNN_Extended_Pretraining.ipynb"
KAGGLE_NOTEBOOK_PATH = ROOT / "kaggle_extended" / "16_Unified_Gated_CNN_Extended_Pretraining.ipynb"


def build_notebook() -> dict:
    """Construct the extended pre-training notebook JSON structure without side effects."""
    cells = []

    def add_md(source: str) -> None:
        cells.append(
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [line + "\n" for line in source.splitlines()],
            }
        )

    def add_code(source: str) -> None:
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in source.splitlines()],
            }
        )

    # 1. Header
    add_md("""# Zero-Leakage Extended Training: Unified Gated Plant CNN (ConvNeXt-V2 + Saliency Gate + Energy OE)

### Experimental Protocol & Architecture:
1. **Clean Backbone Initialization (`convnext_tiny_best.pt`):**
   - Transfers stem, 4 ConvNeXt stages (folding torchvision `.layer_scale` into `.pwconv2`), `head.norm`, and `head.disease_head`.
   - Initializes `SpatialSaliencyGating.conv2.bias = 2.0` (`sigmoid(2.0) ≈ 0.88`) **after** `_init_weights` so Stage 3 activations do not collapse at epoch 0.
   - Zero poisoned warm-starts from earlier leaked runs.
2. **Manifest-Driven Zero-Leakage Data Governance (`seed = 42`):**
   - Loads frozen `plantvillage_development.csv`, `plantvillage_test.csv`, `plantdoc_development.csv`, and `plantdoc_test.csv`.
   - Excludes perceptual test near-duplicates and cross-class label-conflict clusters into `PlantDoc-Quarantine`.
   - Clusters remaining clean PlantDoc development images into `PlantDoc-Train` (`70%`), `PlantDoc-Val` (`15%`), and `PlantDoc-Calib` (`15%`).
   - Enforces zero `sha256` / path / perceptual overlap across all splits and keeps `PlantDoc/test` (`n=236`) and `PlantVillage/test` (`n=10,709`) strictly blind until final reporting.
3. **Hierarchical Taxonomic & Outlier-Exposure Energy Objective:**
   $$\\mathcal{L} = \\mathcal{L}_{\\text{disease}} + 0.35\\,\\mathcal{L}_{\\text{crop}} + 0.10\\,D_{\\text{KL}}(P_{\\text{crop}} \\|\\sum_{d \\in c} P_d) + 0.06\\,\\mathcal{L}_{\\text{mask}} + 0.08\\,\\mathcal{L}_{\\text{energy-OE}}$$
   with margins $m_{\\text{in}} = -7.0$, $m_{\\text{out}} = -2.0$ trained against the 85 strictly non-plant CIFAR-100 `train` classes (excluding 15 flora/produce classes; disjoint synthetic geometric fallback offline) and evaluated separately on held-out `cifar10_test`, `dtd_test`, `synthetic_noise`, and optional `svhn_test`.
4. **Reproducible Export:**
   Saves `unified_gated_plant_cnn_extended_best.pt` (selected solely on `0.7 * pd_val_acc + 0.3 * pv_val_acc`), `plantdoc_split_audit.json`, `logits_eval_bundle.npz`, and `extended_cnn_results.zip`.
""")

    # 2. Imports, Config & Seed
    add_code("""import hashlib, json, math, os, pickle, random, shutil, time, warnings
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, WeightedRandomSampler
import torchvision
from torchvision import transforms
import torchvision.transforms.functional as TF

SMOKE_TEST = os.environ.get("PLANT_SMOKE_TEST", "0") == "1"
SEED = 42
EPOCHS = 1 if SMOKE_TEST else 12
BATCH_SIZE = 16 if SMOKE_TEST else 64
EPOCH_SAMPLES = 64 if SMOKE_TEST else 6144
NUM_WORKERS = 0 if SMOKE_TEST else min(4, os.cpu_count() or 2)

WORKDIR = Path(os.environ.get("PLANT_WORKDIR", "/kaggle/working" if Path("/kaggle").exists() else str(Path.cwd() / "tmp_extended_work")))
TEMP_DIR = Path(os.environ.get("PLANT_TEMPDIR", "/kaggle/temp" if Path("/kaggle").exists() else str(WORKDIR / "temp")))
OUT_DIR = WORKDIR / "extended_cnn_results"
WORKDIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | SMOKE_TEST={SMOKE_TEST}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"GPU Count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_checkpoint_safe(path, map_location="cpu"):
    path = Path(path)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (RuntimeError, pickle.UnpicklingError, ValueError, EOFError) as exc:
        warnings.warn(
            f"weights_only=True failed for {path.name} ({exc}); retrying in compatibility mode (weights_only=False)",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.load(path, map_location=map_location, weights_only=False)

set_seed(SEED)
""")

    # 3. Path & Clean Checkpoint Discovery
    add_code("""SEARCH_ROOTS = []
_seen_roots = set()
for candidate in [
    os.environ.get("PLANT_INPUT_ROOT", ""),
    "/kaggle/input/plantvillage",
    "/kaggle/input/plantdoc",
    "/kaggle/input/plant-doc",
    "/kaggle/input/checkpoints",
    "/kaggle/input/datasets/shubhamkumar12864/plantvillage",
    "/kaggle/input/datasets/shubhamkumar12864/plantdoc",
    "/kaggle/input/datasets/shubhamkumar12864/plant-doc",
    "/kaggle/input/datasets/shubhamkumar12864/checkpoints",
    "/kaggle/input",
    str(Path.cwd() / "kaggle input"),
    str(Path.cwd() / "data"),
    str(Path.cwd() / "checkpoints"),
    str(Path.cwd().parent / "kaggle input"),
    str(Path.cwd().parent / "data"),
    str(Path.cwd().parent / "checkpoints"),
]:
    if candidate:
        p = Path(candidate).resolve()
        if p.is_dir() and p not in _seen_roots:
            _seen_roots.add(p)
            SEARCH_ROOTS.append(p)

print("Search roots:")
for sr in SEARCH_ROOTS:
    print(" -", sr)

def find_file_in_roots(filename: str):
    for sr in SEARCH_ROOTS:
        matches = sorted(sr.rglob(filename))
        if matches:
            return matches[0]
    return None

# Clean initialization ONLY from PlantVillage-pretrained convnext_tiny_best.pt (never from leaked kernels)
init_ckpt = find_file_in_roots("convnext_tiny_best.pt")
if init_ckpt is None:
    raise FileNotFoundError("Clean baseline checkpoint convnext_tiny_best.pt not found under input roots!")
if init_ckpt.name != "convnext_tiny_best.pt":
    raise RuntimeError(f"Unexpected checkpoint: {init_ckpt}")
print(f"Selected Clean Baseline Checkpoint: {init_ckpt}")
""")

    # 4. Canonical Taxonomy & Exact Mapping (NO fuzzy token matching)
    add_code("""CLASSES_38 = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES_38)}
CROPS_14 = sorted({c.split('___')[0] for c in CLASSES_38})
CROP_TO_IDX = {cr: i for i, cr in enumerate(CROPS_14)}
CLASS_TO_CROP_IDX = {i: CROP_TO_IDX[c.split('___')[0]] for i, c in enumerate(CLASSES_38)}
CROP_IDX_LIST = [CLASS_TO_CROP_IDX[i] for i in range(len(CLASSES_38))]

# Exact 28-class mapping matching src/plant_disease/taxonomy.py & data/manifests/plantdoc_to_plantvillage_map.csv
PLANTDOC_TO_PV_MAP = {
    'Apple Scab Leaf': 'Apple___Apple_scab',
    'Apple leaf': 'Apple___healthy',
    'Apple rust leaf': 'Apple___Cedar_apple_rust',
    'Bell_pepper leaf': 'Pepper,_bell___healthy',
    'Bell_pepper leaf spot': 'Pepper,_bell___Bacterial_spot',
    'Blueberry leaf': 'Blueberry___healthy',
    'Cherry leaf': 'Cherry_(including_sour)___healthy',
    'Corn Gray leaf spot': 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn leaf blight': 'Corn_(maize)___Northern_Leaf_Blight',
    'Corn rust leaf': 'Corn_(maize)___Common_rust_',
    'Peach leaf': 'Peach___healthy',
    'Potato leaf early blight': 'Potato___Early_blight',
    'Potato leaf late blight': 'Potato___Late_blight',
    'Raspberry leaf': 'Raspberry___healthy',
    'Soyabean leaf': 'Soybean___healthy',
    'Squash Powdery mildew leaf': 'Squash___Powdery_mildew',
    'Strawberry leaf': 'Strawberry___healthy',
    'Tomato Early blight leaf': 'Tomato___Early_blight',
    'Tomato Septoria leaf spot': 'Tomato___Septoria_leaf_spot',
    'Tomato leaf': 'Tomato___healthy',
    'Tomato leaf bacterial spot': 'Tomato___Bacterial_spot',
    'Tomato leaf late blight': 'Tomato___Late_blight',
    'Tomato leaf mosaic virus': 'Tomato___Tomato_mosaic_virus',
    'Tomato leaf yellow virus': 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato mold leaf': 'Tomato___Leaf_Mold',
    'Tomato two spotted spider mites leaf': 'Tomato___Spider_mites Two-spotted_spider_mite',
    'grape leaf': 'Grape___healthy',
    'grape leaf black rot': 'Grape___Black_rot',
}
if len(PLANTDOC_TO_PV_MAP) != 28:
    raise RuntimeError(f"Expected 28 PlantDoc classes, got {len(PLANTDOC_TO_PV_MAP)}")
if not all(v in CLASS_TO_IDX for v in PLANTDOC_TO_PV_MAP.values()):
    raise RuntimeError("Invalid target label in PLANTDOC_TO_PV_MAP")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def compute_joint_probabilities(d_probs: np.ndarray, c_probs: np.ndarray) -> np.ndarray:
    joint = d_probs * c_probs[..., CROP_IDX_LIST]
    denom = np.sum(joint, axis=-1, keepdims=True)
    return np.where(denom > 0.0, joint / denom, d_probs)

def preprocess_pil_image(img_pil: Image.Image, target_size: int = 224, center_crop: bool = True) -> Image.Image:
    img_rgb = img_pil.convert("RGB")
    if not center_crop:
        return img_rgb.resize((target_size, target_size), Image.Resampling.BILINEAR)
    w, h = img_rgb.size
    if w == target_size and h == target_size:
        return img_rgb
    short_target = int(round(target_size * 256 / 224))
    scale = short_target / min(w, h)
    new_w, new_h = max(target_size, int(round(w * scale))), max(target_size, int(round(h * scale)))
    resized = img_rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    return TF.center_crop(resized, [target_size, target_size])
""")

    # 5. Manifest-Driven Zero-Leakage Data Resolution & PlantDoc 4-Way Split
    add_code("""def _clean_str(val) -> str:
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def compute_perceptual_hashes(img_path: Path):
    with Image.open(img_path) as im:
        gray = im.convert("L")
        arr_a = np.asarray(gray.resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32)
        mean_a = float(arr_a.mean())
        ahash = 0
        for idx, val in enumerate(arr_a.ravel()):
            if val >= mean_a:
                ahash |= (1 << idx)

        arr_d = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
        dhash = 0
        bit = 0
        for row in range(8):
            for col in range(8):
                if arr_d[row, col] > arr_d[row, col + 1]:
                    dhash |= (1 << bit)
                bit += 1
        return dhash, ahash

SAFE_NAMES_CSV = None
SAFE_NAMES_MAP = {}


def _resolve_pd_rel_path(img_root: Path, split_name: str, rel: str):
    direct = img_root / rel
    if direct.is_file():
        return direct
    if SAFE_NAMES_MAP:
        pref = f"{split_name}/"
        mapped = SAFE_NAMES_MAP.get(f"{pref}{rel}")
        if mapped:
            cand_parent = img_root.parent / mapped
            if cand_parent.is_file():
                return cand_parent
            if mapped.startswith(pref):
                cand_rel = img_root / mapped[len(pref):]
                if cand_rel.is_file():
                    return cand_rel
    return None


def resolve_image_dir(manifest_path: Path, dataset_tag: str, split_name: str, sample_rels) -> Path:
    candidates = []
    if dataset_tag == "PlantDoc" and SAFE_NAMES_CSV is not None:
        candidates.append(SAFE_NAMES_CSV.parent / split_name)
    candidates.extend([
        manifest_path.parent.parent / "raw" / dataset_tag / split_name,
        manifest_path.parent.parent / dataset_tag / split_name,
        manifest_path.parent / split_name,
    ])
    for sr in SEARCH_ROOTS:
        candidates.extend([
            sr / "data" / "raw" / dataset_tag / split_name,
            sr / dataset_tag.lower() / split_name,
            sr / dataset_tag / split_name,
            sr / split_name,
        ])
    for cand in candidates:
        if not cand.is_dir():
            continue
        if any(
            (cand / rel).is_file()
            or (dataset_tag == "PlantDoc" and _resolve_pd_rel_path(cand, split_name, rel) is not None)
            for rel in sample_rels
        ):
            return cand
    # Fallback: scan by parent folder matching sample_rel's class directory
    sample_cls = Path(sample_rels[0]).parts[0]
    for sr in SEARCH_ROOTS:
        for match in sr.rglob(sample_cls):
            if match.is_dir() and match.parent.name == split_name and any(
                (match.parent / rel).is_file()
                or (dataset_tag == "PlantDoc" and _resolve_pd_rel_path(match.parent, split_name, rel) is not None)
                for rel in sample_rels
            ):
                return match.parent
    if dataset_tag == "PlantDoc":
        for sr in SEARCH_ROOTS:
            for match in sr.rglob(sample_cls):
                if match.is_dir() and match.parent.name == split_name and any(match.iterdir()):
                    return match.parent
    raise FileNotFoundError(f"Could not locate {dataset_tag}/{split_name} image directory for {sample_rels[0]}")

pv_dev_csv = find_file_in_roots("plantvillage_development.csv")
pv_test_csv = find_file_in_roots("plantvillage_test.csv")
pd_dev_csv = find_file_in_roots("plantdoc_development.csv") or find_file_in_roots("plantdoc_train.csv")
pd_test_csv = find_file_in_roots("plantdoc_test.csv")

for name, p in [("pv_dev", pv_dev_csv), ("pv_test", pv_test_csv), ("pd_dev", pd_dev_csv), ("pd_test", pd_test_csv)]:
    if p is None or not p.is_file():
        raise FileNotFoundError(f"Required manifest {name} not found under {SEARCH_ROOTS}")
print("Resolved manifests:")
print(f"  PV dev : {pv_dev_csv}")
print(f"  PV test: {pv_test_csv}")
print(f"  PD dev : {pd_dev_csv}")
print(f"  PD test: {pd_test_csv}")

pv_dev_df = pd.read_csv(pv_dev_csv)
pv_test_df = pd.read_csv(pv_test_csv)
pd_dev_df = pd.read_csv(pd_dev_csv)
pd_test_df = pd.read_csv(pd_test_csv)

SAFE_NAMES_CSV = find_file_in_roots("safe_names.csv")
if SAFE_NAMES_CSV is not None and SAFE_NAMES_CSV.is_file():
    _sn_df = pd.read_csv(SAFE_NAMES_CSV)
    if {"original_path", "safe_path"}.issubset(_sn_df.columns):
        SAFE_NAMES_MAP = dict(
            zip(
                _sn_df["original_path"].astype(str),
                _sn_df["safe_path"].astype(str),
                strict=True,
            )
        )
        print(f"Loaded safe_names.csv ({len(SAFE_NAMES_MAP)} entries) from {SAFE_NAMES_CSV}")

pv_train_dir = resolve_image_dir(pv_dev_csv, "PlantVillage", "train", pv_dev_df["relative_path"].head(50).tolist())
pv_test_dir = resolve_image_dir(pv_test_csv, "PlantVillage", "test", pv_test_df["relative_path"].head(50).tolist())
pd_train_dir = resolve_image_dir(pd_dev_csv, "PlantDoc", "train", pd_dev_df["relative_path"].head(50).tolist())
pd_test_dir = resolve_image_dir(pd_test_csv, "PlantDoc", "test", pd_test_df["relative_path"].head(50).tolist())

def load_pv_records(df: pd.DataFrame, img_root: Path):
    records = []
    for row in df.to_dict("records"):
        lbl = row["label"]
        if lbl not in CLASS_TO_IDX:
            raise ValueError(f"Unknown PlantVillage label: {lbl!r}")
        abs_p = img_root / row["relative_path"]
        if not abs_p.is_file():
            raise FileNotFoundError(f"Missing PlantVillage file: {abs_p}")
        d_idx = CLASS_TO_IDX[lbl]
        row_sha = _clean_str(row.get("sha256")) or sha256_file(abs_p)
        records.append({
            "domain": "PlantVillage",
            "split": row["split"],
            "relative_path": row["relative_path"],
            "path": str(abs_p),
            "label": lbl,
            "pv_label": lbl,
            "target_idx": d_idx,
            "crop_idx": CLASS_TO_CROP_IDX[d_idx],
            "sha256": row_sha,
            "group_id": _clean_str(row.get("group_id")),
        })
    return records

pv_dev_records = load_pv_records(pv_dev_df, pv_train_dir)
pv_train_records = [r for r in pv_dev_records if r["split"] == "train"]
pv_val_records = [r for r in pv_dev_records if r["split"] == "validation"]
pv_test_records = load_pv_records(pv_test_df, pv_test_dir)

def load_pd_records(df: pd.DataFrame, img_root: Path, split_name: str = ""):
    sha_index = None
    records = []
    for row in df.to_dict("records"):
        lbl = row["label"]
        if lbl not in PLANTDOC_TO_PV_MAP:
            raise ValueError(f"Unmapped PlantDoc label {lbl!r}; fuzzy mapping forbidden!")
        pv_lbl = PLANTDOC_TO_PV_MAP[lbl]
        d_idx = CLASS_TO_IDX[pv_lbl]
        rel = row["relative_path"]
        abs_p = _resolve_pd_rel_path(img_root, split_name, rel) if split_name else (img_root / rel)
        row_sha = _clean_str(row.get("sha256"))
        if abs_p is None or not abs_p.is_file():
            if sha_index is None:
                sha_index = {sha256_file(f): f for f in img_root.rglob("*") if f.is_file()}
            if row_sha and row_sha in sha_index:
                abs_p = sha_index[row_sha]
            else:
                raise FileNotFoundError(f"Missing PlantDoc file: {img_root / rel} (sha={row_sha})")
        if not row_sha:
            row_sha = sha256_file(abs_p)
        dhash, ahash = compute_perceptual_hashes(abs_p)
        records.append({
            "domain": "PlantDoc",
            "relative_path": rel,
            "path": str(abs_p.resolve()),
            "label": lbl,
            "pv_label": pv_lbl,
            "target_idx": d_idx,
            "crop_idx": CLASS_TO_CROP_IDX[d_idx],
            "sha256": row_sha,
            "dhash": dhash,
            "ahash": ahash,
        })
    return records

pd_dev_raw = load_pd_records(pd_dev_df, pd_train_dir, split_name="train")
pd_test_records = load_pd_records(pd_test_df, pd_test_dir, split_name="test")

# Step 1: Quarantine any PlantDoc dev row matching PlantDoc/test by sha256 or perceptual hash
test_shas = {r["sha256"] for r in pd_test_records}
test_phashes = [(r["dhash"], r["ahash"]) for r in pd_test_records]

quarantine_test_leak = []
pd_dev_clean_cand = []
for r in pd_dev_raw:
    leaked = (r["sha256"] in test_shas) or any(
        (r["dhash"] ^ td).bit_count() <= 2 and (r["ahash"] ^ ta).bit_count() <= 4
        for td, ta in test_phashes
    )
    if leaked:
        quarantine_test_leak.append({**r, "assigned_split": "quarantine_test_leak"})
    else:
        pd_dev_clean_cand.append(r)

# Step 2: Connected-component clustering & cross-class label-conflict quarantine
n_cand = len(pd_dev_clean_cand)
parent = list(range(n_cand))
def _find(i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i
def _union(a: int, b: int) -> None:
    ra, rb = _find(a), _find(b)
    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)

for i in range(n_cand):
    ri = pd_dev_clean_cand[i]
    for j in range(i + 1, n_cand):
        rj = pd_dev_clean_cand[j]
        if ri["sha256"] == rj["sha256"] or (
            (ri["dhash"] ^ rj["dhash"]).bit_count() <= 2 and (ri["ahash"] ^ rj["ahash"]).bit_count() <= 4
        ):
            _union(i, j)

comp_map = defaultdict(list)
for i, r in enumerate(pd_dev_clean_cand):
    comp_map[_find(i)].append(r)

quarantine_conflict = []
clean_clusters = []
for comp in comp_map.values():
    if len({r["label"] for r in comp}) >= 2 or len({r["pv_label"] for r in comp}) >= 2:
        for r in comp:
            quarantine_conflict.append({**r, "assigned_split": "quarantine_conflict"})
    else:
        clean_clusters.append(comp)

# Step 3: Cluster-level stratified 70/15/15 split with fixed seed=42
by_pd_label = defaultdict(list)
for comp in clean_clusters:
    by_pd_label[comp[0]["label"]].append(comp)

pd_train_records, pd_val_records, pd_calib_records = [], [], []
split_rng = random.Random(SEED)  # noqa: S311
for pd_lbl in sorted(by_pd_label):
    cls_clusters = sorted(by_pd_label[pd_lbl], key=lambda c: min(x["sha256"] for x in c))
    if pd_lbl == "Tomato two spotted spider mites leaf":
        # 2 dev images / 0 test images -> keep strictly in Train so Val/Calib never hold 1-sample anecdotal classes
        for comp in cls_clusters:
            for r in comp:
                pd_train_records.append({**r, "assigned_split": "train"})
        continue
    split_rng.shuffle(cls_clusters)
    n_c = sum(len(c) for c in cls_clusters)
    target_val = round(0.15 * n_c)
    target_calib = round(0.15 * n_c)
    val_cnt, calib_cnt = 0, 0
    for comp in cls_clusters:
        if val_cnt < target_val:
            for r in comp:
                pd_val_records.append({**r, "assigned_split": "validation"})
            val_cnt += len(comp)
        elif calib_cnt < target_calib:
            for r in comp:
                pd_calib_records.append({**r, "assigned_split": "calibration"})
            calib_cnt += len(comp)
        else:
            for r in comp:
                pd_train_records.append({**r, "assigned_split": "train"})

# Step 4: Strict Zero-Overlap Assertions across ALL splits
def assert_disjoint(splits_dict, check_group=False, check_perceptual=False):
    names = list(splits_dict.keys())
    for idx_a in range(len(names)):
        for idx_b in range(idx_a + 1, len(names)):
            na, nb = names[idx_a], names[idx_b]
            ra, rb = splits_dict[na], splits_dict[nb]
            sha_ov = {x["sha256"] for x in ra} & {x["sha256"] for x in rb}
            path_ov = {x["path"] for x in ra} & {x["path"] for x in rb}
            if sha_ov:
                raise AssertionError(f"SHA-256 overlap between {na} and {nb}: {len(sha_ov)}")
            if path_ov:
                raise AssertionError(f"Path overlap between {na} and {nb}: {len(path_ov)}")
            if check_group:
                ga = {x["group_id"] for x in ra if x.get("group_id")}
                gb = {x["group_id"] for x in rb if x.get("group_id")}
                if ga & gb:
                    raise AssertionError(f"Group ID overlap between {na} and {nb}")
            if check_perceptual:
                pb = [(x["dhash"], x["ahash"]) for x in rb]
                for xa in ra:
                    for db, ab in pb:
                        if (xa["dhash"] ^ db).bit_count() <= 2 and (xa["ahash"] ^ ab).bit_count() <= 4:
                            raise AssertionError(f"Perceptual overlap between {na} and {nb}: {xa['relative_path']}")

assert_disjoint(
    {"pv_train": pv_train_records, "pv_val": pv_val_records, "pv_test": pv_test_records},
    check_group=True,
)
assert_disjoint(
    {"pd_train": pd_train_records, "pd_val": pd_val_records, "pd_calib": pd_calib_records, "pd_test": pd_test_records},
    check_perceptual=True,
)
# Cross-corpus sha256 disjointness
pv_all_shas = {r["sha256"] for r in (pv_train_records + pv_val_records + pv_test_records)}
pd_all_shas = {r["sha256"] for r in (pd_train_records + pd_val_records + pd_calib_records + pd_test_records)}
if pv_all_shas & pd_all_shas:
    raise AssertionError("Cross-dataset SHA-256 overlap detected!")

# Save split audit & composite manifest hash
audit_rows = pd_train_records + pd_val_records + pd_calib_records + quarantine_test_leak + quarantine_conflict
audit_csv_rows = [
    {
        "assigned_split": r["assigned_split"],
        "label": r["label"],
        "pv_label": r["pv_label"],
        "relative_path": r["relative_path"],
        "sha256": r["sha256"],
    }
    for r in audit_rows
]
pd.DataFrame(audit_csv_rows).to_csv(OUT_DIR / "plantdoc_split_assignments.csv", index=False)

manifest_hash_input = "\\n".join(
    f"{r['assigned_split']}:{r['pv_label']}:{r['sha256']}" for r in sorted(audit_rows, key=lambda x: x["sha256"])
) + "\\n" + "\\n".join(
    f"{r['split']}:{r['label']}:{r['sha256']}" for r in sorted(pv_dev_records, key=lambda x: x["sha256"])
)
manifest_sha256 = hashlib.sha256(manifest_hash_input.encode("utf-8")).hexdigest()

split_audit = {
    "seed": SEED,
    "manifest_sha256": manifest_sha256,
    "plantdoc_counts": {
        "train": len(pd_train_records),
        "validation": len(pd_val_records),
        "calibration": len(pd_calib_records),
        "quarantine_test_leak": len(quarantine_test_leak),
        "quarantine_conflict": len(quarantine_conflict),
        "test_blind": len(pd_test_records),
    },
    "plantvillage_counts": {
        "train": len(pv_train_records),
        "validation": len(pv_val_records),
        "test_blind": len(pv_test_records),
    },
    "zero_overlap_verified": True,
    "quarantined_test_leak_paths": [r["relative_path"] for r in quarantine_test_leak],
    "quarantined_conflict_paths": [r["relative_path"] for r in quarantine_conflict],
    "per_split_classes": {
        "pd_train": dict(sorted(Counter(r["pv_label"] for r in pd_train_records).items())),
        "pd_val": dict(sorted(Counter(r["pv_label"] for r in pd_val_records).items())),
        "pd_calib": dict(sorted(Counter(r["pv_label"] for r in pd_calib_records).items())),
        "pd_test": dict(sorted(Counter(r["pv_label"] for r in pd_test_records).items())),
    },
}
(OUT_DIR / "plantdoc_split_audit.json").write_text(json.dumps(split_audit, indent=2), encoding="utf-8")

print("Zero-leakage split summary:")
print(f"  PlantDoc -> Train={len(pd_train_records)}, Val={len(pd_val_records)}, Calib={len(pd_calib_records)}, Quarantine={len(quarantine_test_leak)+len(quarantine_conflict)}, BlindTest={len(pd_test_records)}")
print(f"  PlantVillage -> Train={len(pv_train_records)}, Val={len(pv_val_records)}, BlindTest={len(pv_test_records)}")
print(f"  manifest_sha256 = {manifest_sha256[:16]}...")
""")

    # 6. Pre-Cache Large PlantDoc Images, Augmentations, Samplers & Outlier Exposure (CIFAR-100 85-class + Disjoint OOD Test Suites)
    add_code("""# Pre-downscale oversized PlantDoc smartphone photos once into TEMP_DIR so DataLoader never bottlenecks on 4K JPEGs
PD_CACHE_DIR = TEMP_DIR / "plantdoc_cache_320"
PD_CACHE_DIR.mkdir(parents=True, exist_ok=True)

def pre_cache_plantdoc(records):
    for r in records:
        src = Path(r["path"])
        dst = PD_CACHE_DIR / f"{r['sha256'][:20]}.jpg"
        if not dst.is_file():
            with Image.open(src) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                if min(w, h) > 320:
                    scale = 320.0 / min(w, h)
                    rgb = rgb.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.BILINEAR)
                rgb.save(dst, format="JPEG", quality=95)
        r["cached_path"] = str(dst)

for split_list in (pd_train_records, pd_val_records, pd_calib_records, pd_test_records):
    pre_cache_plantdoc(split_list)
print(f"Cached {len(pd_train_records)+len(pd_val_records)+len(pd_calib_records)+len(pd_test_records)} PlantDoc images to {PD_CACHE_DIR}")

class FastMinkowskiColorConstancy:
    def __init__(self, p: float = 6.0, apply_prob: float = 0.3, eps: float = 1e-6):
        self.p = p
        self.apply_prob = apply_prob
        self.eps = eps

    def __call__(self, img_pil: Image.Image) -> Image.Image:
        if random.random() > self.apply_prob:  # noqa: S311
            return img_pil
        arr = np.asarray(img_pil, dtype=np.float32) / 255.0
        illuminant = np.power(np.mean(np.power(arr, self.p), axis=(0, 1)) + self.eps, 1.0 / self.p)
        scale = np.mean(illuminant) / (illuminant + self.eps)
        corrected = np.clip(arr * scale.reshape(1, 1, 3), 0.0, 1.0)
        return Image.fromarray((corrected * 255.0).astype(np.uint8))

class SimulatedSolarLighting:
    def __init__(self, p: float = 0.4):
        self.p = p

    def __call__(self, img_pil: Image.Image) -> Image.Image:
        if random.random() > self.p:  # noqa: S311
            return img_pil
        arr = np.asarray(img_pil, dtype=np.float32) / 255.0
        h, w, _ = arr.shape
        angle = random.uniform(0.0, 2.0 * math.pi)  # noqa: S311
        gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(gx, gy)
        grad = math.cos(angle) * grid_x + math.sin(angle) * grid_y
        grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
        arr = arr * (1.0 - random.uniform(0.25, 0.60) * grad[:, :, None])  # noqa: S311
        if random.random() < 0.5:  # noqa: S311
            cx = random.uniform(-0.6, 0.6)  # noqa: S311
            cy = random.uniform(-0.6, 0.6)  # noqa: S311
            sigma = random.uniform(0.15, 0.45)  # noqa: S311
            glare = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / (2.0 * sigma ** 2)) * random.uniform(0.25, 0.55)  # noqa: S311
            arr = np.clip(arr + glare[:, :, None], 0.0, 1.0)
        return Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))

class FieldPathologyDataset(Dataset):
    def __init__(self, records, is_train: bool = True):
        self.records = records
        self.is_train = is_train
        self.cc = FastMinkowskiColorConstancy(p=6.0, apply_prob=0.3)
        self.solar = SimulatedSolarLighting(p=0.4)
        self.jitter = transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05)
        self.erasing = transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), value="random")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        img_path = r.get("cached_path", r["path"])
        with Image.open(img_path) as raw:
            img = raw.convert("RGB")
        if self.is_train:
            i, j, h, w = transforms.RandomResizedCrop.get_params(img, scale=(0.55, 1.0), ratio=(0.85, 1.15))
            img = TF.resized_crop(img, i, j, h, w, [224, 224], interpolation=TF.InterpolationMode.BILINEAR)
            if random.random() < 0.5:  # noqa: S311
                img = TF.hflip(img)
            if random.random() < 0.2:  # noqa: S311
                img = TF.vflip(img)
            if random.random() < 0.5:  # noqa: S311
                img = TF.rotate(img, random.uniform(-20.0, 20.0))  # noqa: S311
            img = self.jitter(img)
            img = self.cc(img)
            img = self.solar(img)
            tensor = TF.to_tensor(img)
            tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
            tensor = self.erasing(tensor)
        else:
            img = preprocess_pil_image(img, target_size=224, center_crop=True)
            tensor = TF.to_tensor(img)
            tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return tensor, r["target_idx"], r["crop_idx"]

# Domain (50/50) + Smoothed Inverse-Sqrt Class-Balanced Sampler
def build_balanced_weights(pd_recs, pv_recs):
    pd_counts = Counter(r["target_idx"] for r in pd_recs)
    pv_counts = Counter(r["target_idx"] for r in pv_recs)
    pd_raw = np.array([1.0 / math.sqrt(pd_counts[r["target_idx"]]) for r in pd_recs], dtype=np.float64)
    pv_raw = np.array([1.0 / math.sqrt(pv_counts[r["target_idx"]]) for r in pv_recs], dtype=np.float64)
    pd_norm = 0.5 * pd_raw / pd_raw.sum()
    pv_norm = 0.5 * pv_raw / pv_raw.sum()
    return np.concatenate([pd_norm, pv_norm]).tolist()

def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

sampler_generator = torch.Generator()
sampler_generator.manual_seed(SEED)
loader_generator = torch.Generator()
loader_generator.manual_seed(SEED)

train_pool = pd_train_records + pv_train_records
sample_weights = build_balanced_weights(pd_train_records, pv_train_records)
sampler = WeightedRandomSampler(
    sample_weights,
    num_samples=EPOCH_SAMPLES,
    replacement=True,
    generator=sampler_generator,
)

train_loader = DataLoader(
    FieldPathologyDataset(train_pool, is_train=True),
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
    worker_init_fn=seed_worker,
    generator=loader_generator,
    pin_memory=torch.cuda.is_available(),
)
pd_val_loader = DataLoader(FieldPathologyDataset(pd_val_records, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, worker_init_fn=seed_worker, pin_memory=torch.cuda.is_available())
pd_calib_loader = DataLoader(FieldPathologyDataset(pd_calib_records, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, worker_init_fn=seed_worker, pin_memory=torch.cuda.is_available())
pd_test_loader = DataLoader(FieldPathologyDataset(pd_test_records, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, worker_init_fn=seed_worker, pin_memory=torch.cuda.is_available())
pv_val_loader = DataLoader(FieldPathologyDataset(pv_val_records, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, worker_init_fn=seed_worker, pin_memory=torch.cuda.is_available())
pv_test_loader = DataLoader(FieldPathologyDataset(pv_test_records, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, worker_init_fn=seed_worker, pin_memory=torch.cuda.is_available())

# Outlier Exposure (85 non-plant CIFAR-100 train classes) & Held-Out Disjoint OOD Test Suites
MEAN_T = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
STD_T = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
CIFAR100_FLORA_EXCLUDE = {
    "maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree",
    "orchid", "poppy", "rose", "sunflower", "tulip",
    "apple", "mushroom", "orange", "pear", "sweet_pepper",
}

def eval_pil_transform(img_pil: Image.Image) -> torch.Tensor:
    img = preprocess_pil_image(img_pil, target_size=224, center_crop=True)
    tensor = TF.to_tensor(img)
    return TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

class Uint8ResizeDataset(Dataset):
    def __init__(self, data_nhwc: np.ndarray):
        self.data = data_nhwc
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        t = torch.from_numpy(self.data[idx].astype(np.float32) / 255.0).permute(2, 0, 1)
        t = F.interpolate(t.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).squeeze(0)
        return (t - self.mean) / self.std

def generate_train_synthetic_oe_batch(n: int, rng_gen: np.random.Generator, size: int = 224) -> torch.Tensor:
    \"\"\"Structured geometric synthetic OE (flat colors, gradients, checkerboards) disjoint from test noise/textures.\"\"\"
    imgs = np.empty((n, 3, size, size), dtype=np.float32)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, size, dtype=np.float32), np.linspace(0.0, 1.0, size, dtype=np.float32), indexing="ij")
    for i in range(n):
        kind = i % 3
        if kind == 0:
            color = rng_gen.uniform(0.05, 0.95, size=(3, 1, 1)).astype(np.float32)
            imgs[i] = np.broadcast_to(color, (3, size, size)).copy()
        elif kind == 1:
            ang = rng_gen.uniform(0.0, 2.0 * math.pi)
            proj = np.cos(ang) * xx + np.sin(ang) * yy
            proj = (proj - proj.min()) / (proj.max() - proj.min() + 1e-6)
            c1 = rng_gen.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
            c2 = rng_gen.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
            imgs[i] = c1 * proj[None, :, :] + c2 * (1.0 - proj[None, :, :])
        else:
            freq = int(rng_gen.integers(4, 28))
            checker = (((xx * freq).astype(np.int32) + (yy * freq).astype(np.int32)) % 2).astype(np.float32)
            c1 = rng_gen.uniform(0.0, 0.4, size=(3, 1, 1)).astype(np.float32)
            c2 = rng_gen.uniform(0.6, 1.0, size=(3, 1, 1)).astype(np.float32)
            imgs[i] = c1 * checker[None, :, :] + c2 * (1.0 - checker[None, :, :])
    t = torch.from_numpy(imgs)
    return (t - MEAN_T) / STD_T

def generate_disjoint_noise_ood(n: int, rng_gen: np.random.Generator, size: int = 224) -> torch.Tensor:
    \"\"\"Held-out i.i.d. Uniform [0,1] & Gaussian N(0.5, 0.25^2) white noise suite (never sampled during OE training).\"\"\"
    imgs = np.empty((n, 3, size, size), dtype=np.float32)
    for i in range(n):
        if i % 2 == 0:
            imgs[i] = rng_gen.uniform(0.0, 1.0, size=(3, size, size)).astype(np.float32)
        else:
            imgs[i] = np.clip(rng_gen.normal(0.5, 0.25, size=(3, size, size)).astype(np.float32), 0.0, 1.0)
    t = torch.from_numpy(imgs)
    return (t - MEAN_T) / STD_T

def generate_disjoint_texture_ood(n: int, rng_gen: np.random.Generator, size: int = 224) -> torch.Tensor:
    \"\"\"Held-out multi-scale 2D Fourier fractal color textures (offline fallback for DTD test; disjoint from OE training).\"\"\"
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    freq = np.sqrt(fx ** 2 + fy ** 2)
    freq[0, 0] = 1.0
    imgs = np.empty((n, 3, size, size), dtype=np.float32)
    for i in range(n):
        alpha = float(rng_gen.uniform(1.0, 2.2))
        envelope = np.power(freq, -alpha).astype(np.float32)
        envelope[0, 0] = 0.0
        for ch in range(3):
            re = rng_gen.normal(0.0, 1.0, size=(size, size))
            im = rng_gen.normal(0.0, 1.0, size=(size, size))
            tex = np.fft.ifft2((re + 1j * im) * envelope).real.astype(np.float32)
            tex = (tex - tex.min()) / (tex.max() - tex.min() + 1e-6)
            imgs[i, ch] = tex
    t = torch.from_numpy(imgs)
    return (t - MEAN_T) / STD_T

cifar100_oe_uint8 = None
oe_train_source = "synthetic_offline_fallback"
ood_test_loaders = {}
skip_ood_downloads = (
    SMOKE_TEST
    or os.environ.get("PLANT_SKIP_OOD_DOWNLOAD", "0") == "1"
    or os.environ.get("PLANT_SKIP_CIFAR10_DOWNLOAD", "0") == "1"
)

if not skip_ood_downloads:
    try:
        c100_train = torchvision.datasets.CIFAR100(root=str(TEMP_DIR / "cifar100"), train=True, download=True)
        excluded_ids = {i for i, name in enumerate(c100_train.classes) if name in CIFAR100_FLORA_EXCLUDE}
        if len(excluded_ids) != 15:
            raise RuntimeError(f"Expected 15 excluded flora/produce CIFAR-100 classes, found {len(excluded_ids)}")
        oe_cls_ids = {i for i in range(len(c100_train.classes)) if i not in excluded_ids}
        if len(oe_cls_ids) != 85:
            raise RuntimeError(f"Expected 85 non-plant CIFAR-100 OE classes, found {len(oe_cls_ids)}")
        oe_indices = [i for i, t in enumerate(c100_train.targets) if t in oe_cls_ids]
        cifar100_oe_uint8 = c100_train.data[oe_indices]
        oe_train_source = "cifar100_85_non_plant"
        print(f"CIFAR-100 OE Train ready: {len(cifar100_oe_uint8)} imgs across {len(oe_cls_ids)} non-plant classes (15 flora/produce excluded)")
    except Exception as exc:
        print(f"Notice: CIFAR-100 download unavailable ({exc}); falling back to disjoint synthetic geometric OE.")

    try:
        c10_test = torchvision.datasets.CIFAR10(root=str(TEMP_DIR / "cifar10"), train=False, download=True)
        ood_test_loaders["cifar10_test"] = DataLoader(
            Uint8ResizeDataset(c10_test.data),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            worker_init_fn=seed_worker,
            pin_memory=torch.cuda.is_available(),
        )
        print(f"Held-out OOD suite ready -> cifar10_test: {len(c10_test)} imgs")
    except Exception as exc:
        print(f"Notice: CIFAR-10 test download unavailable ({exc}); skipping cifar10_test.")

    try:
        dtd_test = torchvision.datasets.DTD(root=str(TEMP_DIR / "dtd"), split="test", download=True, transform=eval_pil_transform)
        ood_test_loaders["dtd_test"] = DataLoader(
            dtd_test,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            worker_init_fn=seed_worker,
            pin_memory=torch.cuda.is_available(),
        )
        print(f"Held-out OOD suite ready -> dtd_test: {len(dtd_test)} imgs")
    except Exception as exc:
        print(f"Notice: DTD test download unavailable ({exc}); using disjoint procedural Fourier textures fallback.")

    try:
        svhn_test = torchvision.datasets.SVHN(root=str(TEMP_DIR / "svhn"), split="test", download=True, transform=eval_pil_transform)
        ood_test_loaders["svhn_test"] = DataLoader(
            svhn_test,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            worker_init_fn=seed_worker,
            pin_memory=torch.cuda.is_available(),
        )
        print(f"Held-out OOD suite ready -> svhn_test: {len(svhn_test)} imgs")
    except Exception as exc:
        print(f"Notice: SVHN test download unavailable ({exc}); continuing without svhn_test.")

if "dtd_test" not in ood_test_loaders:
    n_tex_ood = 64 if SMOKE_TEST else 500
    tex_ood_t = generate_disjoint_texture_ood(n_tex_ood, np.random.default_rng(2027))
    ood_test_loaders["textures_disjoint"] = DataLoader(
        TensorDataset(tex_ood_t),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    print(f"Held-out OOD suite ready -> textures_disjoint: {len(tex_ood_t)} imgs")

n_noise_ood = 64 if SMOKE_TEST else 1000
noise_ood_t = generate_disjoint_noise_ood(n_noise_ood, np.random.default_rng(1999))
ood_test_loaders["synthetic_noise"] = DataLoader(
    TensorDataset(noise_ood_t),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)
print(f"Held-out OOD suite ready -> synthetic_noise: {len(noise_ood_t)} imgs | OE source={oe_train_source}")

oe_train_rng = np.random.default_rng(SEED + 101)
def sample_oe_batch(n: int) -> torch.Tensor:
    if cifar100_oe_uint8 is None:
        return generate_train_synthetic_oe_batch(n, oe_train_rng)
    idx = oe_train_rng.integers(0, len(cifar100_oe_uint8), size=n)
    batch_np = cifar100_oe_uint8[idx].astype(np.float32) / 255.0
    batch_t = torch.from_numpy(batch_np).permute(0, 3, 1, 2)
    flip_mask = oe_train_rng.random(n) < 0.5
    if np.any(flip_mask):
        flip_t = torch.from_numpy(flip_mask)
        batch_t[flip_t] = torch.flip(batch_t[flip_t], dims=[3])
    crop_size = int(oe_train_rng.integers(24, 33))
    if crop_size < 32:
        top = int(oe_train_rng.integers(0, 33 - crop_size))
        left = int(oe_train_rng.integers(0, 33 - crop_size))
        batch_t = batch_t[:, :, top:top + crop_size, left:left + crop_size]
    batch_t = F.interpolate(batch_t, size=(224, 224), mode="bilinear", align_corners=False)
    gain = torch.from_numpy(oe_train_rng.uniform(0.85, 1.15, size=(n, 1, 1, 1)).astype(np.float32))
    bias = torch.from_numpy(oe_train_rng.uniform(-0.08, 0.08, size=(n, 1, 1, 1)).astype(np.float32))
    batch_t = torch.clamp(batch_t * gain + bias, 0.0, 1.0)
    return (batch_t - MEAN_T) / STD_T
""")

    # 7. UnifiedGatedPlantCNN Architecture & Clean Weight Transfer
    add_code("""class GRN(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.sqrt(torch.sum(x.float() ** 2, dim=(1, 2), keepdim=True) + self.eps).type_as(x)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x

class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_res = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        return input_res + x

class SpatialSaliencyGating(nn.Module):
    def __init__(self, in_channels: int, alpha: float = 0.1, init_gate_bias: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.init_gate_bias = float(init_gate_bias)
        reduced = max(16, in_channels // 4)
        self.conv1 = nn.Conv2d(in_channels, reduced, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(1, reduced)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(reduced, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        self.reset_gate_bias()

    def reset_gate_bias(self):
        if self.conv2.bias is not None:
            nn.init.constant_(self.conv2.bias, self.init_gate_bias)

    def forward(self, x: torch.Tensor):
        mask = self.sigmoid(self.conv2(self.act(self.norm(self.conv1(x)))))
        gain = self.alpha + (1.0 - self.alpha) * mask
        return x * gain, mask

class HierarchicalConditionedHead(nn.Module):
    def __init__(self, in_features: int = 768, num_crops: int = 14, num_diseases: int = 38):
        super().__init__()
        self.norm = nn.LayerNorm(in_features, eps=1e-6)
        self.crop_head = nn.Linear(in_features, num_crops)
        self.crop_proj = nn.Linear(num_crops, in_features)
        self.disease_head = nn.Linear(in_features, num_diseases)

    def forward(self, feat: torch.Tensor):
        feat = self.norm(feat)
        crop_logits = self.crop_head(feat)
        crop_probs = torch.softmax(crop_logits, dim=-1)
        conditioned_feat = feat + self.crop_proj(crop_probs)
        disease_logits = self.disease_head(conditioned_feat)
        return disease_logits, crop_logits

class UnifiedGatedPlantCNN(nn.Module):
    def __init__(self, num_crops=14, num_diseases=38, dims=(96, 192, 384, 768), depths=(3, 3, 9, 3), init_gate_bias=2.0):
        super().__init__()
        self.num_crops = num_crops
        self.num_diseases = num_diseases
        self.init_gate_bias = float(init_gate_bias)

        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            nn.GroupNorm(1, dims[0]),
        ))
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                nn.GroupNorm(1, dims[i]),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            ))

        self.stages = nn.ModuleList([
            nn.Sequential(*[ConvNeXtV2Block(dim=dims[i]) for _ in range(depths[i])])
            for i in range(4)
        ])

        self.saliency_gating = SpatialSaliencyGating(in_channels=dims[2], alpha=0.1, init_gate_bias=self.init_gate_bias)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = HierarchicalConditionedHead(in_features=dims[3], num_crops=num_crops, num_diseases=num_diseases)

        self.apply(self._init_weights)
        # Restore conv2.bias AFTER self.apply(_init_weights) so initial gate starts ~0.88
        self.saliency_gating.reset_gate_bias()

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, nn.GroupNorm)):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward_features(self, x: torch.Tensor):
        x = self.stages[0](self.downsample_layers[0](x))
        x = self.stages[1](self.downsample_layers[1](x))
        x = self.stages[2](self.downsample_layers[2](x))
        x, mask = self.saliency_gating(x)
        x = self.stages[3](self.downsample_layers[3](x))
        return self.avgpool(x).flatten(1), mask

    def forward(self, x: torch.Tensor, return_mask: bool = True):
        feat, mask = self.forward_features(x)
        disease_logits, crop_logits = self.head(feat)
        if return_mask:
            return disease_logits, crop_logits, mask
        return disease_logits, crop_logits

    def compute_energy(self, logits: torch.Tensor, temperature: float = 1.0):
        return -temperature * torch.logsumexp(logits / temperature, dim=-1)

    def load_pretrained_backbone(self, ckpt_path: str):
        checkpoint = load_checkpoint_safe(ckpt_path, map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state, dict):
            raise ValueError(f"Invalid checkpoint format from {ckpt_path}")

        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}

        prefix_map = (
            ("features.0.", "downsample_layers.0."),
            ("features.1.", "stages.0."),
            ("features.2.", "downsample_layers.1."),
            ("features.3.", "stages.1."),
            ("features.4.", "downsample_layers.2."),
            ("features.5.", "stages.2."),
            ("features.6.", "downsample_layers.3."),
            ("features.7.", "stages.3."),
            ("classifier.0.", "head.norm."),
            ("classifier.2.", "head.disease_head."),
            ("norm.", "head.norm."),
            ("disease_head.", "head.disease_head."),
            ("crop_head.", "head.crop_head."),
        )

        def _translate_key(key: str) -> str:
            mapped = key
            for src_prefix, dst_prefix in prefix_map:
                if key.startswith(src_prefix):
                    mapped = dst_prefix + key[len(src_prefix):]
                    break
            if mapped.endswith(".layer_scale"):
                return mapped
            return (
                mapped.replace(".block.0.", ".dwconv.")
                .replace(".block.2.", ".norm.")
                .replace(".block.3.", ".pwconv1.")
                .replace(".block.5.", ".pwconv2.")
            )

        model_dict = self.state_dict()
        matched = {}
        layer_scales = {}
        unexpected_keys = []
        shape_mismatches = []

        for k, v in state.items():
            if k in model_dict:
                if model_dict[k].shape == v.shape:
                    matched[k] = v
                else:
                    shape_mismatches.append(f"{k}: ckpt={tuple(v.shape)} vs model={tuple(model_dict[k].shape)}")
                continue

            m_k = _translate_key(k)
            if m_k.endswith(".layer_scale"):
                prefix = m_k[:-len(".layer_scale")]
                layer_scales[prefix] = v.reshape(-1)
                continue

            if m_k in model_dict:
                if model_dict[m_k].shape == v.shape:
                    matched[m_k] = v
                else:
                    shape_mismatches.append(
                        f"{k} -> {m_k}: ckpt={tuple(v.shape)} vs model={tuple(model_dict[m_k].shape)}"
                    )
            else:
                unexpected_keys.append(k)

        folded_count = 0
        for prefix, gamma in layer_scales.items():
            w_key = f"{prefix}.pwconv2.weight"
            b_key = f"{prefix}.pwconv2.bias"
            folded_here = False
            if w_key in matched and matched[w_key].shape[0] == gamma.shape[0]:
                matched[w_key] = matched[w_key] * gamma.view(-1, 1)
                folded_here = True
            if b_key in matched and matched[b_key].shape[0] == gamma.shape[0]:
                matched[b_key] = matched[b_key] * gamma
                folded_here = True
            if folded_here:
                folded_count += 1
            else:
                unexpected_keys.append(f"{prefix}.layer_scale")

        if not matched:
            raise RuntimeError(f"No compatible tensors matched from checkpoint {ckpt_path}")

        load_res = self.load_state_dict(matched, strict=False)
        missing_keys = list(load_res.missing_keys)
        all_unexpected = sorted(set(unexpected_keys) | set(shape_mismatches) | set(load_res.unexpected_keys))
        return {
            "matched": len(matched),
            "missing": len(missing_keys),
            "unexpected": len(all_unexpected),
            "folded_layer_scales": folded_count,
            "missing_keys": missing_keys,
            "unexpected_keys": all_unexpected,
        }

raw_model = UnifiedGatedPlantCNN(num_crops=len(CROPS_14), num_diseases=len(CLASSES_38), init_gate_bias=2.0)
if abs(raw_model.saliency_gating.conv2.bias.item() - 2.0) >= 1e-6:
    raise RuntimeError(f"Expected initial gate bias 2.0, got {raw_model.saliency_gating.conv2.bias.item()}")
transfer_stats = raw_model.load_pretrained_backbone(str(init_ckpt))
print("Transfer Stats:", transfer_stats)
if transfer_stats["folded_layer_scales"] != 18:
    raise RuntimeError(f"Expected 18 folded layer scales, got {transfer_stats['folded_layer_scales']}")
if transfer_stats["unexpected"] != 0:
    raise RuntimeError(f"Unexpected keys in checkpoint: {transfer_stats['unexpected_keys']}")

raw_model = raw_model.to(device)
model = nn.DataParallel(raw_model) if torch.cuda.device_count() > 1 else raw_model
""")

    # 8. Loss Function, Differential LR & Cosine + Linear Warmup Schedule
    add_code("""class UnifiedExtendedLoss(nn.Module):
    def __init__(
        self,
        crop_weight: float = 0.35,
        taxonomic_weight: float = 0.10,
        mask_weight: float = 0.06,
        energy_weight: float = 0.08,
        m_in: float = -7.0,
        m_out: float = -2.0,
    ):
        super().__init__()
        self.crop_weight = crop_weight
        self.taxonomic_weight = taxonomic_weight
        self.mask_weight = mask_weight
        self.energy_weight = energy_weight
        self.m_in = m_in
        self.m_out = m_out
        self.disease_ce = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.crop_ce = nn.CrossEntropyLoss()

        incidence = torch.zeros(len(CLASSES_38), len(CROPS_14), dtype=torch.float32)
        for d_i, c_i in CLASS_TO_CROP_IDX.items():
            incidence[d_i, c_i] = 1.0
        self.register_buffer("incidence", incidence)

    def forward(self, d_logits, c_logits, mask, y_d, y_c, ood_d_logits=None):
        d_f, c_f, m_f = d_logits.float(), c_logits.float(), mask.float()
        l_d = self.disease_ce(d_f, y_d)
        l_c = self.crop_ce(c_f, y_c)

        # D_KL(P_crop || sum_{d in c} P_d)
        p_crop = F.softmax(c_f, dim=-1).clamp(min=1e-7)
        p_dis = F.softmax(d_f, dim=-1)
        p_agg = (p_dis @ self.incidence).clamp(min=1e-7)
        l_tax = torch.sum(p_crop * (torch.log(p_crop) - torch.log(p_agg)), dim=-1).mean()

        # Spatial saliency sparsity + non-collapse contrast
        l_mask = torch.abs(m_f.mean() - 0.35) + 0.25 * F.relu(0.06 - m_f.std())

        # Energy-bounded Outlier Exposure margin
        e_in = -torch.logsumexp(d_f, dim=-1)
        l_eng = torch.mean(F.relu(e_in - self.m_in) ** 2)
        if ood_d_logits is not None:
            e_out = -torch.logsumexp(ood_d_logits.float(), dim=-1)
            l_eng = l_eng + torch.mean(F.relu(self.m_out - e_out) ** 2)

        total = (
            l_d
            + self.crop_weight * l_c
            + self.taxonomic_weight * l_tax
            + self.mask_weight * l_mask
            + self.energy_weight * l_eng
        )
        return total, {
            "l_d": float(l_d.item()),
            "l_c": float(l_c.item()),
            "l_tax": float(l_tax.item()),
            "l_mask": float(l_mask.item()),
            "l_eng": float(l_eng.item()),
            "e_in_mean": float(e_in.mean().item()),
        }

criterion = UnifiedExtendedLoss().to(device)

# Differential LR: backbone=5e-5, new heads / gating / GRN=3e-4
new_or_adapted_params, backbone_params = [], []
for name, param in raw_model.named_parameters():
    if not param.requires_grad:
        continue
    if name.startswith("saliency_gating.") or name.startswith("head.") or ".grn." in name:
        new_or_adapted_params.append(param)
    else:
        backbone_params.append(param)

optimizer = torch.optim.AdamW(
    [
        {"params": backbone_params, "lr": 5e-5},
        {"params": new_or_adapted_params, "lr": 3e-4},
    ],
    weight_decay=1e-2,
)

steps_per_epoch = max(1, len(train_loader))
total_steps = max(1, EPOCHS * steps_per_epoch)
warmup_steps = steps_per_epoch

def lr_lambda(step: int) -> float:
    if step < warmup_steps:
        return 0.1 + 0.9 * ((step + 1) / float(warmup_steps))
    if total_steps <= warmup_steps:
        return 1.0
    progress = (step - warmup_steps) / float(total_steps - warmup_steps)
    return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
use_amp = torch.cuda.is_available()
scaler = torch.amp.GradScaler("cuda") if use_amp else None
print(f"Optimizer configured: backbone={len(backbone_params)} tensors (5e-5), heads/gating/GRN={len(new_or_adapted_params)} tensors (3e-4).")
""")

    # 9. Zero-Leakage Training & Validation Selection Loop
    add_code("""@torch.no_grad()
def predict_loader(net, loader):
    net.eval()
    d_list, c_list, yd_list, yc_list, mask_means = [], [], [], [], []
    for x, y_d, y_c in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            d_logits, c_logits, mask = net(x)
        d_list.append(d_logits.float().cpu().numpy())
        c_list.append(c_logits.float().cpu().numpy())
        yd_list.append(y_d.numpy())
        yc_list.append(y_c.numpy())
        mask_means.append(float(mask.float().mean().item()))
    return {
        "d_logits": np.concatenate(d_list, axis=0),
        "c_logits": np.concatenate(c_list, axis=0),
        "y_d": np.concatenate(yd_list, axis=0),
        "y_c": np.concatenate(yc_list, axis=0),
        "mask_mean": float(np.mean(mask_means)) if mask_means else 0.0,
    }

def raw_energy(logits: np.ndarray) -> np.ndarray:
    mx = np.max(logits, axis=1, keepdims=True)
    return -(mx.squeeze(1) + np.log(np.sum(np.exp(logits - mx), axis=1)))

def score_predictions(pred_dict):
    d_probs = torch.softmax(torch.from_numpy(pred_dict["d_logits"]), dim=-1).numpy()
    c_probs = torch.softmax(torch.from_numpy(pred_dict["c_logits"]), dim=-1).numpy()
    joint = compute_joint_probabilities(d_probs, c_probs)
    y_pred_j = np.argmax(joint, axis=1)
    y_pred_d = np.argmax(d_probs, axis=1)
    y_pred_c = np.argmax(c_probs, axis=1)
    y_d, y_c = pred_dict["y_d"], pred_dict["y_c"]
    acc_j = float(np.mean(y_pred_j == y_d))
    acc_marg = float(np.mean(y_pred_d == y_d))
    present_labels = sorted(set(y_d.tolist()))
    macro_f1_j = float(f1_score(y_d, y_pred_j, labels=present_labels, average="macro", zero_division=0))
    crop_acc = float(np.mean(y_pred_c == y_c))
    consistency = float(np.mean([1.0 if CLASS_TO_CROP_IDX[int(pd_i)] == int(pc_i) else 0.0 for pd_i, pc_i in zip(y_pred_d, y_pred_c, strict=True)]))
    energies = raw_energy(pred_dict["d_logits"])
    return {
        "joint_acc": acc_j,
        "marginal_acc": acc_marg,
        "joint_macro_f1": macro_f1_j,
        "crop_acc": crop_acc,
        "consistency": consistency,
        "mask_mean": float(pred_dict["mask_mean"]),
        "energy_mean": float(np.mean(energies)),
    }

pd_val_0 = score_predictions(predict_loader(model, pd_val_loader))
pv_val_0 = score_predictions(predict_loader(model, pv_val_loader))
best_val_score = float(0.7 * pd_val_0["joint_acc"] + 0.3 * pv_val_0["joint_acc"])
save_path = WORKDIR / "unified_gated_plant_cnn_extended_best.pt"

def save_checkpoint(path: Path, epoch_idx: int, val_score: float, pd_metrics, pv_metrics):
    clean_state = {str(k): v.detach().cpu() for k, v in raw_model.state_dict().items()}
    torch.save({
        "model_state_dict": clean_state,
        "architecture": "unified_gated_cnn",
        "classes": [str(c) for c in CLASSES_38],
        "crops": [str(c) for c in CROPS_14],
        "image_size": int(224),
        "normalization_mean": [float(v) for v in IMAGENET_MEAN],
        "normalization_std": [float(v) for v in IMAGENET_STD],
        "manifest_sha256": str(manifest_sha256),
        "seed": int(SEED),
        "epoch": int(epoch_idx),
        "val_score": float(val_score),
        "pd_val_joint_acc": float(pd_metrics["joint_acc"]),
        "pv_val_joint_acc": float(pv_metrics["joint_acc"]),
    }, path)

save_checkpoint(save_path, 0, best_val_score, pd_val_0, pv_val_0)
print(f"Epoch 00 Baseline -> PD-Val Joint Acc: {pd_val_0['joint_acc']*100:.2f}% | PV-Val Joint Acc: {pv_val_0['joint_acc']*100:.2f}% | Saliency: {pd_val_0['mask_mean']:.3f}")

history = []
for epoch in range(1, EPOCHS + 1):
    model.train()
    t0 = time.time()
    running_loss, n_batches = 0.0, 0
    for x, y_d, y_c in train_loader:
        x = x.to(device, non_blocking=True)
        y_d = y_d.to(device, non_blocking=True)
        y_c = y_c.to(device, non_blocking=True)
        n_ood = max(torch.cuda.device_count() * 2, min(24, max(4, x.size(0) // 3)))
        x_ood = sample_oe_batch(n_ood).to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            d_logits, c_logits, mask = model(x)
            ood_d_logits, _, _ = model(x_ood)
            loss, parts = criterion(d_logits, c_logits, mask, y_d, y_c, ood_d_logits=ood_d_logits)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        running_loss += float(loss.item())
        n_batches += 1

    ep_time = time.time() - t0
    pd_m = score_predictions(predict_loader(model, pd_val_loader))
    pv_m = score_predictions(predict_loader(model, pv_val_loader))
    val_score = float(0.7 * pd_m["joint_acc"] + 0.3 * pv_m["joint_acc"])
    avg_loss = running_loss / max(1, n_batches)

    row = {
        "epoch": epoch,
        "loss": avg_loss,
        "pd_val_joint_acc": pd_m["joint_acc"],
        "pd_val_macro_f1": pd_m["joint_macro_f1"],
        "pv_val_joint_acc": pv_m["joint_acc"],
        "val_score": val_score,
        "pd_val_crop_acc": pd_m["crop_acc"],
        "pd_val_consistency": pd_m["consistency"],
        "pd_val_saliency": pd_m["mask_mean"],
        "lr_backbone": optimizer.param_groups[0]["lr"],
        "lr_head": optimizer.param_groups[1]["lr"],
        "time_s": ep_time,
    }
    history.append(row)
    print(
        f"Epoch [{epoch:02d}/{EPOCHS}] ({ep_time:.1f}s) | Loss: {avg_loss:.4f} | "
        f"PD-Val: {pd_m['joint_acc']*100:.2f}% (F1={pd_m['joint_macro_f1']*100:.2f}%) | "
        f"PV-Val: {pv_m['joint_acc']*100:.2f}% | Score: {val_score*100:.2f}% | Mask: {pd_m['mask_mean']:.3f}"
    )

    if val_score > best_val_score:
        best_val_score = val_score
        save_checkpoint(save_path, epoch, best_val_score, pd_m, pv_m)
        print(f"  -> Saved new best checkpoint (val_score={best_val_score*100:.2f}%)")
""")

    # 10. Single Final Blind Reporting Pass + Export Val/Calib/Test/OOD Logits & Archive
    add_code("""best_ckpt = torch.load(save_path, map_location="cpu", weights_only=True)
raw_model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
raw_model = raw_model.to(device).eval()

@torch.no_grad()
def predict_ood_loader(net, loader):
    net.eval()
    d_list, c_list = [], []
    for batch in loader:
        xb = batch[0] if isinstance(batch, (list, tuple)) else batch
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            dl, cl, _ = net(xb)
        d_list.append(dl.float().cpu().numpy())
        c_list.append(cl.float().cpu().numpy())
    return np.concatenate(d_list, axis=0), np.concatenate(c_list, axis=0)

pd_val_out = predict_loader(raw_model, pd_val_loader)
pd_calib_out = predict_loader(raw_model, pd_calib_loader)
pd_test_out = predict_loader(raw_model, pd_test_loader)
pv_val_out = predict_loader(raw_model, pv_val_loader)
pv_test_out = predict_loader(raw_model, pv_test_loader)
ood_suite_outputs = {
    suite_name: predict_ood_loader(raw_model, suite_loader)
    for suite_name, suite_loader in ood_test_loaders.items()
}

npz_payload = {
    "pd_val_d_logits": pd_val_out["d_logits"], "pd_val_c_logits": pd_val_out["c_logits"], "pd_val_y_d": pd_val_out["y_d"], "pd_val_y_c": pd_val_out["y_c"],
    "pd_calib_d_logits": pd_calib_out["d_logits"], "pd_calib_c_logits": pd_calib_out["c_logits"], "pd_calib_y_d": pd_calib_out["y_d"], "pd_calib_y_c": pd_calib_out["y_c"],
    "pd_test_d_logits": pd_test_out["d_logits"], "pd_test_c_logits": pd_test_out["c_logits"], "pd_test_y_d": pd_test_out["y_d"], "pd_test_y_c": pd_test_out["y_c"],
    "pv_val_d_logits": pv_val_out["d_logits"], "pv_val_c_logits": pv_val_out["c_logits"], "pv_val_y_d": pv_val_out["y_d"], "pv_val_y_c": pv_val_out["y_c"],
    "pv_test_d_logits": pv_test_out["d_logits"], "pv_test_c_logits": pv_test_out["c_logits"], "pv_test_y_d": pv_test_out["y_d"], "pv_test_y_c": pv_test_out["y_c"],
    "ood_suite_names": np.array(list(ood_suite_outputs.keys())),
}
for suite_name, (suite_d, suite_c) in ood_suite_outputs.items():
    npz_payload[f"ood_{suite_name}_d_logits"] = suite_d
    npz_payload[f"ood_{suite_name}_c_logits"] = suite_c
np.savez_compressed(OUT_DIR / "logits_eval_bundle.npz", **npz_payload)

# Post-hoc calibration preview (fit T on Val, fit q_hat & OOD threshold on Calib, evaluate once on blind Test)
def fit_temp(logits: np.ndarray, y_true: np.ndarray) -> float:
    row_i = np.arange(len(y_true))
    def _nll(t):
        sc = logits / t
        mx = np.max(sc, axis=1, keepdims=True)
        lse = mx.squeeze(1) + np.log(np.sum(np.exp(sc - mx), axis=1))
        return float(np.mean(lse - sc[row_i, y_true]))
    return float(minimize_scalar(_nll, bounds=(0.05, 10.0), method="bounded").x)

def softmax_t(logits: np.ndarray, temp: float) -> np.ndarray:
    sc = logits / temp
    sc = sc - np.max(sc, axis=1, keepdims=True)
    e = np.exp(sc)
    return e / np.sum(e, axis=1, keepdims=True)

temp_d = fit_temp(pd_val_out["d_logits"], pd_val_out["y_d"])
temp_c = fit_temp(pd_val_out["c_logits"], pd_val_out["y_c"])

cal_joint = compute_joint_probabilities(softmax_t(pd_calib_out["d_logits"], temp_d), softmax_t(pd_calib_out["c_logits"], temp_c))
aps_scores = []
for i, p in enumerate(cal_joint):
    s_idx = np.argsort(p)[::-1]
    c_p = np.cumsum(p[s_idx])
    rk = int(np.where(s_idx == pd_calib_out["y_d"][i])[0][0])
    aps_scores.append(float(c_p[rk]))
n_cal = len(aps_scores)
q_hat_95 = float(np.quantile(aps_scores, min(1.0, math.ceil((n_cal + 1) * 0.95) / n_cal), method="higher"))

calib_energies = raw_energy(pd_calib_out["d_logits"])
energy_thresh = float(np.percentile(calib_energies, 95.0))

pd_test_m = score_predictions(pd_test_out)
pv_test_m = score_predictions(pv_test_out)

# Check APS coverage on blind PlantDoc/test
pd_test_joint = compute_joint_probabilities(softmax_t(pd_test_out["d_logits"], temp_d), softmax_t(pd_test_out["c_logits"], temp_c))
pd_cov, pd_sizes = [], []
for i, p in enumerate(pd_test_joint):
    s_idx = np.argsort(p)[::-1]
    c_p = np.cumsum(p[s_idx])
    cut = min(int(np.searchsorted(c_p, q_hat_95, side="left")), len(s_idx) - 1)
    pset = s_idx[: cut + 1]
    pd_cov.append(int(pd_test_out["y_d"][i] in pset))
    pd_sizes.append(len(pset))

# Per-suite OOD AUROC, AUPR-OOD, FPR@95%TPR, and tau_E operating point vs PlantDoc/test and PlantVillage/test
def score_ood_suite(id_logits: np.ndarray, ood_logits: np.ndarray, tau_e: float) -> dict:
    id_e = raw_energy(id_logits)
    ood_e = raw_energy(ood_logits)
    y_ood = np.concatenate([np.zeros(len(id_e), dtype=int), np.ones(len(ood_e), dtype=int)])
    e_all = np.concatenate([id_e, ood_e])
    auroc = float(roc_auc_score(y_ood, e_all))
    aupr_ood = float(average_precision_score(y_ood, e_all))
    fpr_c, tpr_c, _ = roc_curve(1 - y_ood, -e_all)
    valid_tpr = np.where(tpr_c >= 0.95)[0]
    fpr_95 = float(fpr_c[valid_tpr[0]]) if len(valid_tpr) > 0 else 1.0
    return {
        "auroc": auroc,
        "aupr_ood": aupr_ood,
        "fpr95": fpr_95,
        "id_energy_mean": float(np.mean(id_e)),
        "id_energy_std": float(np.std(id_e)),
        "ood_energy_mean": float(np.mean(ood_e)),
        "ood_energy_std": float(np.std(ood_e)),
        "id_tpr_at_tau_e": float(np.mean(id_e <= tau_e)),
        "ood_fpr_at_tau_e": float(np.mean(ood_e <= tau_e)),
        "n_id": int(len(id_e)),
        "n_ood": int(len(ood_e)),
    }

ood_vs_pd_test = {
    suite_name: score_ood_suite(pd_test_out["d_logits"], suite_d, energy_thresh)
    for suite_name, (suite_d, _) in ood_suite_outputs.items()
}
ood_vs_pv_test = {
    suite_name: score_ood_suite(pv_test_out["d_logits"], suite_d, energy_thresh)
    for suite_name, (suite_d, _) in ood_suite_outputs.items()
}
pd_test_e = raw_energy(pd_test_out["d_logits"])
pv_test_e = raw_energy(pv_test_out["d_logits"])

# Per-class recall check on PlantVillage classes (highlighting classes absent from PlantDoc)
pv_joint = compute_joint_probabilities(softmax_t(pv_test_out["d_logits"], temp_d), softmax_t(pv_test_out["c_logits"], temp_c))
pv_pred = np.argmax(pv_joint, axis=1)
pv_only_classes = [c for c in CLASSES_38 if c not in set(PLANTDOC_TO_PV_MAP.values())]
pv_only_recall = {}
for cls_name in pv_only_classes:
    c_idx = CLASS_TO_IDX[cls_name]
    mask_c = pv_test_out["y_d"] == c_idx
    pv_only_recall[cls_name] = float(np.mean(pv_pred[mask_c] == c_idx)) if np.any(mask_c) else 0.0

pd.DataFrame(history).to_csv(OUT_DIR / "extended_training_history.csv", index=False)
calibration_preview = {
    "temperature": temp_d,
    "crop_temperature": temp_c,
    "q_hat": q_hat_95,
    "energy_threshold": energy_thresh,
    "conformal_method": "aps",
    "oe_train_source": oe_train_source,
    "ood_suite_names": list(ood_suite_outputs.keys()),
    "pd_test_aps_coverage": float(np.mean(pd_cov)),
    "pd_test_aps_mean_size": float(np.mean(pd_sizes)),
    "ood_suites_vs_pd_test": ood_vs_pd_test,
    "ood_suites_vs_pv_test": ood_vs_pv_test,
    "ood_macro_auroc_vs_pd_test": float(np.mean([m["auroc"] for m in ood_vs_pd_test.values()])),
    "ood_macro_fpr95_vs_pd_test": float(np.mean([m["fpr95"] for m in ood_vs_pd_test.values()])),
    "ood_macro_auroc_vs_pv_test": float(np.mean([m["auroc"] for m in ood_vs_pv_test.values()])),
    "ood_macro_fpr95_vs_pv_test": float(np.mean([m["fpr95"] for m in ood_vs_pv_test.values()])),
    "pd_test_energy_mean": float(np.mean(pd_test_e)),
    "pd_test_energy_std": float(np.std(pd_test_e)),
    "pv_test_energy_mean": float(np.mean(pv_test_e)),
    "pv_test_energy_std": float(np.std(pv_test_e)),
}
(OUT_DIR / "calibration_preview.json").write_text(json.dumps(calibration_preview, indent=2), encoding="utf-8")

summary = {
    "best_epoch": int(best_ckpt["epoch"]),
    "best_val_score": float(best_ckpt["val_score"]),
    "manifest_sha256": manifest_sha256,
    "pd_test_blind": pd_test_m,
    "pv_test_blind": pv_test_m,
    "pv_only_class_recall": pv_only_recall,
    "calibration_preview": calibration_preview,
}
(OUT_DIR / "extended_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
shutil.copy2(save_path, OUT_DIR / "unified_gated_plant_cnn_extended_best.pt")
shutil.make_archive(str(WORKDIR / "extended_cnn_results"), "zip", str(OUT_DIR))

print("\\n================ SINGLE FINAL BLIND REPORT ================")
print(f"Best Checkpoint Epoch: {best_ckpt['epoch']} | Val Score: {best_ckpt['val_score']*100:.2f}%")
print(f"Blind PlantDoc/test (n={len(pd_test_out['y_d'])}): Joint Acc={pd_test_m['joint_acc']*100:.2f}% | Macro-F1 (27 cls)={pd_test_m['joint_macro_f1']*100:.2f}% | Crop Acc={pd_test_m['crop_acc']*100:.2f}%")
print(f"Blind PlantVillage/test (n={len(pv_test_out['y_d'])}): Joint Acc={pv_test_m['joint_acc']*100:.2f}% | Macro-F1 (38 cls)={pv_test_m['joint_macro_f1']*100:.2f}%")
print("PV-only classes blind recall:", {k: round(v * 100, 1) for k, v in pv_only_recall.items()})
print(f"APS (alpha=0.05, q_hat={q_hat_95:.4f}): Coverage={np.mean(pd_cov)*100:.2f}% | Mean Size={np.mean(pd_sizes):.2f}")
print(f"OOD Suites ({oe_train_source}):")
for suite_name in ood_suite_outputs:
    m_pd = ood_vs_pd_test[suite_name]
    m_pv = ood_vs_pv_test[suite_name]
    print(
        f"  [{suite_name} n={m_pd['n_ood']}] vs PD-test: AUROC={m_pd['auroc']:.4f} FPR95={m_pd['fpr95']*100:.2f}% | "
        f"vs PV-test: AUROC={m_pv['auroc']:.4f} FPR95={m_pv['fpr95']*100:.2f}% | E_ood={m_pd['ood_energy_mean']:.2f}"
    )
print(f"Artifacts written to {OUT_DIR} and {WORKDIR / 'extended_cnn_results.zip'}")
""")

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> None:
    """Regenerate both the tracked notebook and Kaggle submission notebook identically."""
    notebook_json = build_notebook()
    for out_path in (NOTEBOOK_PATH, KAGGLE_NOTEBOOK_PATH):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(notebook_json, f, indent=2)
        print(f"Generated Zero-Leakage Extended Pre-Training Notebook: {out_path}")


if __name__ == "__main__":
    main()
