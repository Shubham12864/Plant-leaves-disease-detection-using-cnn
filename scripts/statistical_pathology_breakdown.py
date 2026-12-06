#!/usr/bin/env python3
"""Fine-Grained Statistical Pathology & Crop Breakdown for Unified Gated Plant CNN.

Evaluates BOTH marginal (disease head) and hierarchical Bayes-conditioned joint predictions
on blind PlantDoc/test (n=236, strictly 27 present classes) and blind PlantVillage/test
(n=10,709, 38 classes, including explicit check on the 4 formerly poisoned classes).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plant_disease.calibration import (  # noqa: E402
    adaptive_expected_calibration_error,
    apply_temperature_scaling,
    brier_score,
    compute_joint_probabilities_batch,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_bins,
)
from src.plant_disease.checkpoint_io import load_checkpoint  # noqa: E402
from src.plant_disease.models.unified_gated_cnn import build_unified_plant_cnn  # noqa: E402
from src.plant_disease.taxonomy import (  # noqa: E402
    CLASSES_38,
    CLASS_TO_CROP_IDX,
    CLASS_TO_IDX,
    CROPS_14,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PLANTDOC_TO_PV_MAP,
    preprocess_pil_image,
)

OUTPUT_DIR = ROOT / "reports" / "unified_extended"
DEFAULT_BUNDLE = OUTPUT_DIR / "logits_eval_bundle.npz"
DEFAULT_CKPT = OUTPUT_DIR / "unified_gated_plant_cnn_extended_best.pt"
DEFAULT_CAL_CFG = OUTPUT_DIR / "calibration_config.json"
THESIS_FIGURES_DIR = ROOT / "thesis" / "figures"

CROP_IDX_LIST = [CLASS_TO_CROP_IDX[i] for i in range(len(CLASSES_38))]
CROP_IDX_ARR = np.array(CROP_IDX_LIST, dtype=np.int64)
POISONED_FOUR_CLASSES = (
    "Apple___Black_rot",
    "Cherry_(including_sour)___Powdery_mildew",
    "Peach___Bacterial_spot",
    "Tomato___Target_Spot",
)
PV_ONLY_CLASSES = sorted(c for c in CLASSES_38 if c not in set(PLANTDOC_TO_PV_MAP.values()))
PV_ONLY_INDICES = {CLASS_TO_IDX[c] for c in PV_ONLY_CLASSES}
SEED = 42


def _eval_image_paths(model: torch.nn.Module, image_paths: list[Path], batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    d_chunks, c_chunks, tensors = [], [], []
    for img_p in image_paths:
        with Image.open(img_p) as raw:
            img_rgb = preprocess_pil_image(raw, target_size=224, center_crop=True)
        tensors.append(TF.normalize(TF.to_tensor(img_rgb), mean=IMAGENET_MEAN, std=IMAGENET_STD))
        if len(tensors) == batch_size:
            with torch.no_grad():
                d_log, c_log = model(torch.stack(tensors, dim=0), return_mask=False)
            d_chunks.append(d_log.numpy())
            c_chunks.append(c_log.numpy())
            tensors.clear()
    if tensors:
        with torch.no_grad():
            d_log, c_log = model(torch.stack(tensors, dim=0), return_mask=False)
        d_chunks.append(d_log.numpy())
        c_chunks.append(c_log.numpy())
    return np.concatenate(d_chunks, axis=0), np.concatenate(c_chunks, axis=0)


def _load_bundle(bundle_path: Path, ckpt_path: Path, eval_from_ckpt: bool) -> dict[str, np.ndarray]:
    if not eval_from_ckpt and bundle_path.is_file():
        npz = np.load(bundle_path, allow_pickle=False)
        return {k: npz[k] for k in npz.files}

    model = build_unified_plant_cnn(num_crops=len(CROPS_14), num_diseases=len(CLASSES_38))
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    pd_test_df = pd.read_csv(ROOT / "data" / "manifests" / "plantdoc_test.csv")
    pd_test_root = ROOT / "data" / "raw" / "PlantDoc" / "test"
    pd_yd = np.array([CLASS_TO_IDX[PLANTDOC_TO_PV_MAP[lbl]] for lbl in pd_test_df["label"]], dtype=np.int64)
    pd_yc = np.array([CLASS_TO_CROP_IDX[int(y)] for y in pd_yd], dtype=np.int64)
    pd_d, pd_c = _eval_image_paths(model, [pd_test_root / p for p in pd_test_df["relative_path"]])

    pv_test_df = pd.read_csv(ROOT / "data" / "manifests" / "plantvillage_test.csv")
    pv_root = ROOT / "data" / "raw" / "PlantVillage" / "test"
    pv_yd = np.array([CLASS_TO_IDX[lbl] for lbl in pv_test_df["label"]], dtype=np.int64)
    pv_yc = np.array([CLASS_TO_CROP_IDX[int(y)] for y in pv_yd], dtype=np.int64)
    pv_d, pv_c = _eval_image_paths(model, [pv_root / p for p in pv_test_df["relative_path"]])

    return {
        "pd_test_d_logits": pd_d, "pd_test_c_logits": pd_c, "pd_test_y_d": pd_yd, "pd_test_y_c": pd_yc,
        "pv_test_d_logits": pv_d, "pv_test_c_logits": pv_c, "pv_test_y_d": pv_yd, "pv_test_y_c": pv_yc,
    }


def _fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, present_labels: np.ndarray, n_classes: int) -> float:
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm)[present_labels].astype(np.float64)
    fp = (np.sum(cm, axis=0)[present_labels] - tp).astype(np.float64)
    fn = (np.sum(cm, axis=1)[present_labels] - tp).astype(np.float64)
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(np.mean(f1))


def _bootstrap_classification_cis(
    y_true_d: np.ndarray,
    y_pred_d: np.ndarray,
    y_true_c: np.ndarray,
    y_pred_c: np.ndarray,
    present_labels: np.ndarray,
    oom_mask: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = SEED,
) -> dict[str, list[float]]:
    n = len(y_true_d)
    n_cls = len(CLASSES_38)
    rng = np.random.default_rng(seed)

    acc_b = np.empty(n_bootstrap, dtype=np.float64)
    mf1_b = np.empty(n_bootstrap, dtype=np.float64)
    c_acc_b = np.empty(n_bootstrap, dtype=np.float64)
    oom_b = np.empty(n_bootstrap, dtype=np.float64)
    cons_b = np.empty(n_bootstrap, dtype=np.float64)

    d_correct = (y_true_d == y_pred_d).astype(np.float64)
    c_correct = (y_true_c == y_pred_c).astype(np.float64)
    cons_arr = (CROP_IDX_ARR[y_pred_d] == y_pred_c).astype(np.float64)
    oom_arr = oom_mask.astype(np.float64)

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        acc_b[b] = float(np.mean(d_correct[idx]))
        c_acc_b[b] = float(np.mean(c_correct[idx]))
        oom_b[b] = float(np.mean(oom_arr[idx]))
        cons_b[b] = float(np.mean(cons_arr[idx]))
        mf1_b[b] = _fast_macro_f1(y_true_d[idx], y_pred_d[idx], present_labels, n_cls)

    def _ci(arr: np.ndarray) -> list[float]:
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "accuracy": _ci(acc_b),
        "macro_f1": _ci(mf1_b),
        "crop_family_accuracy": _ci(c_acc_b),
        "out_of_mapping_rate": _ci(oom_b),
        "taxonomic_consistency": _ci(cons_b),
    }


def _calibration_block(probs: np.ndarray, y_true: np.ndarray, include_adaptive: bool = False) -> dict[str, Any]:
    bins = reliability_bins(probs, y_true, n_bins=15)
    out: dict[str, Any] = {
        "ece_15bin": float(expected_calibration_error(probs, y_true, n_bins=15)),
        "mce_15bin": float(maximum_calibration_error(probs, y_true, n_bins=15)),
        "brier": float(brier_score(probs, y_true)),
        "mean_confidence": float(np.mean(np.max(probs, axis=1))),
        "bin_counts_15": [int(b.count) for b in bins],
    }
    if include_adaptive:
        out["adaptive_ece_10bin"] = float(adaptive_expected_calibration_error(probs, y_true, n_bins=10))
    return out


def _topk_accuracy(probs: np.ndarray, y_true: np.ndarray, k: int) -> float:
    topk = np.argsort(probs, axis=1)[:, -k:]
    hits = [int(y_true[i]) in topk[i] for i in range(len(y_true))]
    return float(np.mean(hits))


def _evaluate_split(
    split_name: str,
    d_logits: np.ndarray,
    c_logits: np.ndarray,
    y_d: np.ndarray,
    y_c: np.ndarray,
    temp_d: float,
    temp_c: float,
    include_adaptive_ece: bool,
) -> dict[str, Any]:
    d_probs_raw = apply_temperature_scaling(d_logits, 1.0)
    c_probs_raw = apply_temperature_scaling(c_logits, 1.0)
    joint_probs_raw = compute_joint_probabilities_batch(d_probs_raw, c_probs_raw, CROP_IDX_LIST)

    d_probs_cal = apply_temperature_scaling(d_logits, temp_d)
    c_probs_cal = apply_temperature_scaling(c_logits, temp_c)
    joint_probs_cal = compute_joint_probabilities_batch(d_probs_cal, c_probs_cal, CROP_IDX_LIST)

    present_classes = sorted(set(y_d.tolist()))
    present_arr = np.array(present_classes, dtype=np.int64)
    zero_support_classes = [CLASSES_38[i] for i in range(len(CLASSES_38)) if i not in set(present_classes)]
    absent_idx_set = set(range(len(CLASSES_38))) - set(present_classes)

    present_crops = sorted(set(y_c.tolist()))
    y_pred_c = np.argmax(c_probs_cal, axis=1)
    c_prec, c_rec, c_f1, _ = precision_recall_fscore_support(
        y_c, y_pred_c, labels=present_crops, average="macro", zero_division=0
    )
    c_f1_14 = precision_recall_fscore_support(
        y_c, y_pred_c, labels=list(range(len(CROPS_14))), average="macro", zero_division=0
    )[2]
    crop_acc = float(np.mean(y_c == y_pred_c))

    def _head_metrics(probs_cal: np.ndarray, probs_raw: np.ndarray) -> dict[str, Any]:
        y_pred = np.argmax(probs_cal, axis=1)
        acc = float(np.mean(y_d == y_pred))
        mp, mr, mf1, _ = precision_recall_fscore_support(
            y_d, y_pred, labels=present_classes, average="macro", zero_division=0
        )
        wf1 = precision_recall_fscore_support(
            y_d, y_pred, labels=present_classes, average="weighted", zero_division=0
        )[2]
        cons = float(np.mean(CROP_IDX_ARR[y_pred] == y_pred_c))
        oom_pv_only = np.array([int(p) in PV_ONLY_INDICES for p in y_pred], dtype=bool)
        oom_absent_test = np.array([int(p) in absent_idx_set for p in y_pred], dtype=bool)
        cis = _bootstrap_classification_cis(
            y_d, y_pred, y_c, y_pred_c, present_arr, oom_pv_only, n_bootstrap=2000, seed=SEED
        )
        return {
            "accuracy": acc,
            "balanced_accuracy": float(mr),
            "macro_precision": float(mp),
            "macro_recall": float(mr),
            "macro_f1": float(mf1),
            "weighted_f1": float(wf1),
            "top3_accuracy": _topk_accuracy(probs_cal, y_d, 3),
            "top5_accuracy": _topk_accuracy(probs_cal, y_d, 5),
            "taxonomic_consistency": cons,
            "out_of_mapping_count_pv_only_10": int(oom_pv_only.sum()),
            "out_of_mapping_rate_pv_only_10": float(oom_pv_only.mean()),
            "out_of_mapping_count_absent_11": int(oom_absent_test.sum()),
            "out_of_mapping_rate_absent_11": float(oom_absent_test.mean()),
            "calibration_raw": _calibration_block(probs_raw, y_d, include_adaptive=include_adaptive_ece),
            "calibration_temp_scaled": _calibration_block(probs_cal, y_d, include_adaptive=include_adaptive_ece),
            "bootstrap_ci95": cis,
        }

    marginal = _head_metrics(d_probs_cal, d_probs_raw)
    hierarchical_joint = _head_metrics(joint_probs_cal, joint_probs_raw)

    # Per-class metrics (based on hierarchical_joint predictions, scored over all 38 or 27 present)
    y_pred_joint = np.argmax(joint_probs_cal, axis=1)
    p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(
        y_d, y_pred_joint, labels=list(range(len(CLASSES_38))), average=None, zero_division=0
    )
    per_class = {}
    for idx, cls_name in enumerate(CLASSES_38):
        if int(s_cls[idx]) > 0:
            per_class[cls_name] = {
                "support": int(s_cls[idx]),
                "precision": float(p_cls[idx]),
                "recall": float(r_cls[idx]),
                "f1": float(f_cls[idx]),
            }

    return {
        "split": split_name,
        "evaluated_samples": int(len(y_d)),
        "classes_scored": int(len(present_classes)),
        "classes_with_zero_support": zero_support_classes,
        "crop_family_accuracy": crop_acc,
        "crops_present": int(len(present_crops)),
        "crop_macro_precision_present": float(c_prec),
        "crop_macro_recall_present": float(c_rec),
        "crop_macro_f1_present": float(c_f1),
        "crop_macro_f1_14": float(c_f1_14),
        "marginal": marginal,
        "hierarchical_joint": hierarchical_joint,
        "per_class_joint": per_class,
    }


def _save_crop_confusion_and_csv(y_true_c: np.ndarray, y_pred_c: np.ndarray) -> pd.DataFrame:
    n_crops = len(CROPS_14)
    cm = np.zeros((n_crops, n_crops), dtype=int)
    for t, p in zip(y_true_c, y_pred_c, strict=True):
        cm[t, p] += 1

    crop_stats = []
    for c_i, c_name in enumerate(CROPS_14):
        tp = cm[c_i, c_i]
        fn = np.sum(cm[c_i, :]) - tp
        fp = np.sum(cm[:, c_i]) - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        crop_stats.append({
            "crop_family": c_name,
            "total_samples": int(tp + fn),
            "true_positives": int(tp),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
        })

    df_crops = pd.DataFrame(crop_stats)
    df_crops.to_csv(OUTPUT_DIR / "per_crop_metrics.csv", index=False)

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(f"Field Crop Family Confusion Matrix (PlantDoc/test, n={len(y_true_c)})", fontsize=13.5, fontweight="bold", pad=15)
    plt.colorbar(fraction=0.046, pad=0.04)
    tick_marks = np.arange(n_crops)
    short_crops = [c.replace("_", " ")[:12] for c in CROPS_14]
    plt.xticks(tick_marks, short_crops, rotation=45, ha="right", fontsize=9)
    plt.yticks(tick_marks, short_crops, fontsize=9)
    plt.xlabel("Predicted Crop Family", fontsize=11, fontweight="bold")
    plt.ylabel("True Botanical Crop Family", fontsize=11, fontweight="bold")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(n_crops):
        for j in range(n_crops):
            if cm[i, j] > 0:
                plt.text(
                    j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8,
                )

    plt.tight_layout()
    cm_path = OUTPUT_DIR / "confusion_matrix_crops.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()

    if THESIS_FIGURES_DIR.is_dir():
        shutil.copy2(cm_path, THESIS_FIGURES_DIR / "fig_crop_confusion.png")

    return df_crops


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical pathology breakdown on blind PlantDoc & PlantVillage test sets.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--calibration-config", type=Path, default=DEFAULT_CAL_CFG)
    parser.add_argument("--eval-from-checkpoint", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = _load_bundle(args.bundle, args.checkpoint, args.eval_from_checkpoint)

    if args.calibration_config.is_file():
        cal_cfg = json.loads(args.calibration_config.read_text(encoding="utf-8"))
        temp_d = float(cal_cfg.get("temperature", 1.0))
        temp_c = float(cal_cfg.get("crop_temperature", 1.0))
    else:
        temp_d, temp_c = 1.0, 1.0

    pd_eval = _evaluate_split(
        "PlantDoc/test",
        bundle["pd_test_d_logits"],
        bundle["pd_test_c_logits"],
        bundle["pd_test_y_d"],
        bundle["pd_test_y_c"],
        temp_d,
        temp_c,
        include_adaptive_ece=True,
    )
    pv_eval = _evaluate_split(
        "PlantVillage/test",
        bundle["pv_test_d_logits"],
        bundle["pv_test_c_logits"],
        bundle["pv_test_y_d"],
        bundle["pv_test_y_c"],
        temp_d,
        temp_c,
        include_adaptive_ece=False,
    )

    pd_c_probs = apply_temperature_scaling(bundle["pd_test_c_logits"], temp_c)
    df_crops = _save_crop_confusion_and_csv(bundle["pd_test_y_c"], np.argmax(pd_c_probs, axis=1))

    poisoned_check = {
        cls_name: pv_eval["per_class_joint"].get(cls_name, {})
        for cls_name in POISONED_FOUR_CLASSES
    }
    pv_only_check = {
        cls_name: pv_eval["per_class_joint"].get(cls_name, {})
        for cls_name in PV_ONLY_CLASSES
    }

    manifest_sha = ""
    ext_summary = OUTPUT_DIR / "extended_summary.json"
    if ext_summary.is_file():
        manifest_sha = json.loads(ext_summary.read_text(encoding="utf-8")).get("manifest_sha256", "")

    pd_joint = pd_eval["hierarchical_joint"]
    pd_marg = pd_eval["marginal"]

    summary = {
        "protocol": "zero_leakage_statistical_pathology_v3",
        "manifest_sha256": manifest_sha,
        "temperature_disease": float(temp_d),
        "temperature_crop": float(temp_c),
        "n_bootstrap": 2000,
        "seed": SEED,
        # Top-level canonical PlantDoc/test fields
        "evaluated_samples": pd_eval["evaluated_samples"],
        "classes_scored": pd_eval["classes_scored"],
        "classes_with_zero_support": pd_eval["classes_with_zero_support"],
        "top1_disease_accuracy": pd_marg["accuracy"],
        "joint_conditioned_top1_accuracy": pd_joint["accuracy"],
        "joint_macro_f1_27": pd_joint["macro_f1"],
        "marginal_macro_f1_27": pd_marg["macro_f1"],
        "top3_disease_accuracy": pd_joint["top3_accuracy"],
        "top5_disease_accuracy": pd_joint["top5_accuracy"],
        "crop_family_accuracy": pd_eval["crop_family_accuracy"],
        "biological_consistency": pd_joint["taxonomic_consistency"],
        "macro_crop_f1_present_13": pd_eval["crop_macro_f1_present"],
        "macro_crop_f1": float(df_crops["f1_score"].mean()),
        "out_of_mapping_rate": pd_joint["out_of_mapping_rate_pv_only_10"],
        "plantdoc_test": pd_eval,
        "plantvillage_test": pv_eval,
        "plantvillage_formerly_poisoned_4_classes": poisoned_check,
        "plantvillage_only_10_classes": pv_only_check,
    }

    (OUTPUT_DIR / "statistical_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print("\n================ STATISTICAL BENCHMARK (BLIND TEST) ================")
    print(
        f"PlantDoc/test (n={pd_eval['evaluated_samples']}, {pd_eval['classes_scored']} classes): "
        f"Joint Acc={pd_joint['accuracy']*100:.2f}% {pd_joint['bootstrap_ci95']['accuracy']} | "
        f"Joint Macro-F1(27)={pd_joint['macro_f1']*100:.2f}% | "
        f"Marg Acc={pd_marg['accuracy']*100:.2f}% | Crop Acc={pd_eval['crop_family_accuracy']*100:.2f}% | "
        f"OOM(10)={pd_joint['out_of_mapping_rate_pv_only_10']*100:.2f}% | "
        f"ECE(raw->cal)={pd_joint['calibration_raw']['ece_15bin']:.4f}->{pd_joint['calibration_temp_scaled']['ece_15bin']:.4f}"
    )
    pv_joint = pv_eval["hierarchical_joint"]
    print(
        f"PlantVillage/test (n={pv_eval['evaluated_samples']}, {pv_eval['classes_scored']} classes): "
        f"Joint Acc={pv_joint['accuracy']*100:.2f}% | Joint Macro-F1(38)={pv_joint['macro_f1']*100:.2f}% | "
        f"Crop Acc={pv_eval['crop_family_accuracy']*100:.2f}% | "
        f"ECE(raw->cal)={pv_joint['calibration_raw']['ece_15bin']:.4f}->{pv_joint['calibration_temp_scaled']['ece_15bin']:.4f}"
    )
    print("Formerly poisoned 4 PV classes (Joint recall / F1):")
    for cls_name, metrics in poisoned_check.items():
        print(f"  {cls_name:<42} n={metrics['support']:>3} rec={metrics['recall']*100:6.2f}% f1={metrics['f1']*100:6.2f}%")
    print("✅ Saved statistical_benchmark_summary.json, per_crop_metrics.csv, confusion_matrix_crops.png")


if __name__ == "__main__":
    main()
