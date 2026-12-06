#!/usr/bin/env python3
"""Zero-Leakage Split Conformal Calibration & OOD Evaluation for Unified Gated Plant CNN.

Protocol (strictly zero-leakage):
1. Temperature scaling (disease T, crop T_crop) and RAPS (k_reg, lambda) are fitted
   strictly on PlantDoc-Val (n=342).
2. Split conformal quantiles q_hat (alpha in {0.05, 0.10, 0.20}) for THR, APS (deterministic
   & randomized), and RAPS (deterministic & randomized) plus the pre-committed 95th-percentile
   Helmholtz free-energy threshold tau_E are fitted strictly on PlantDoc-Calib (n=342).
3. Final metrics are evaluated on blind PlantDoc/test (n=236, 27 present classes) and
   blind PlantVillage/test (n=10,709, 38 classes) plus all held-out OOD test suites
   (cifar10_test, dtd_test, svhn_test, synthetic_noise) with 2,000-resample bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plant_disease.calibration import (  # noqa: E402
    apply_temperature_scaling,
    aps_calibrate,
    aps_predict,
    bootstrap_ood_metrics,
    compute_energy_scores,
    compute_joint_probabilities_batch,
    conformal_calibrate,
    conformal_predict,
    evaluate_prediction_sets,
    fit_temperature,
    raps_calibrate,
    raps_predict,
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
CROP_IDX_LIST = [CLASS_TO_CROP_IDX[i] for i in range(len(CLASSES_38))]
ALPHAS = (0.05, 0.10, 0.20)
SEED = 42


def _eval_image_paths(
    model: torch.nn.Module,
    image_paths: list[Path],
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a checkpoint over image paths without splitting or leaking."""
    d_chunks, c_chunks = [], []
    tensors = []
    for img_p in image_paths:
        with Image.open(img_p) as raw:
            img_rgb = preprocess_pil_image(raw, target_size=224, center_crop=True)
        t = TF.normalize(TF.to_tensor(img_rgb), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        tensors.append(t)
        if len(tensors) == batch_size:
            batch = torch.stack(tensors, dim=0)
            with torch.no_grad():
                d_log, c_log = model(batch, return_mask=False)
            d_chunks.append(d_log.numpy())
            c_chunks.append(c_log.numpy())
            tensors.clear()
    if tensors:
        batch = torch.stack(tensors, dim=0)
        with torch.no_grad():
            d_log, c_log = model(batch, return_mask=False)
        d_chunks.append(d_log.numpy())
        c_chunks.append(c_log.numpy())
    return np.concatenate(d_chunks, axis=0), np.concatenate(c_chunks, axis=0)


def _load_from_checkpoint_splits(ckpt_path: Path) -> dict[str, Any]:
    """Fallback evaluator if logits_eval_bundle.npz is absent (never splits PlantDoc/test)."""
    model = build_unified_plant_cnn(num_crops=len(CROPS_14), num_diseases=len(CLASSES_38))
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    assign_df = pd.read_csv(OUTPUT_DIR / "plantdoc_split_assignments.csv")
    pd_train_root = ROOT / "data" / "raw" / "PlantDoc" / "train"
    pd_test_df = pd.read_csv(ROOT / "data" / "manifests" / "plantdoc_test.csv")
    pd_test_root = ROOT / "data" / "raw" / "PlantDoc" / "test"
    pv_test_df = pd.read_csv(ROOT / "data" / "manifests" / "plantvillage_test.csv")
    pv_root = ROOT / "data" / "raw" / "PlantVillage" / "test"

    def _eval_pd_split(split_name: str):
        sub = assign_df[assign_df["assigned_split"] == split_name]
        paths = [pd_train_root / p for p in sub["relative_path"]]
        y_d = np.array([CLASS_TO_IDX[lbl] for lbl in sub["pv_label"]], dtype=np.int64)
        y_c = np.array([CLASS_TO_CROP_IDX[int(y)] for y in y_d], dtype=np.int64)
        d_log, c_log = _eval_image_paths(model, paths)
        return d_log, c_log, y_d, y_c

    pd_val_d, pd_val_c, pd_val_yd, pd_val_yc = _eval_pd_split("validation")
    pd_cal_d, pd_cal_c, pd_cal_yd, pd_cal_yc = _eval_pd_split("calibration")

    pd_test_paths = [pd_test_root / p for p in pd_test_df["relative_path"]]
    pd_test_yd = np.array([CLASS_TO_IDX[PLANTDOC_TO_PV_MAP[lbl]] for lbl in pd_test_df["label"]], dtype=np.int64)
    pd_test_yc = np.array([CLASS_TO_CROP_IDX[int(y)] for y in pd_test_yd], dtype=np.int64)
    pd_test_d, pd_test_c = _eval_image_paths(model, pd_test_paths)

    pv_test_paths = [pv_root / p for p in pv_test_df["relative_path"]]
    pv_test_yd = np.array([CLASS_TO_IDX[lbl] for lbl in pv_test_df["label"]], dtype=np.int64)
    pv_test_yc = np.array([CLASS_TO_CROP_IDX[int(y)] for y in pv_test_yd], dtype=np.int64)
    pv_test_d, pv_test_c = _eval_image_paths(model, pv_test_paths)

    return {
        "pd_val_d_logits": pd_val_d, "pd_val_c_logits": pd_val_c, "pd_val_y_d": pd_val_yd, "pd_val_y_c": pd_val_yc,
        "pd_calib_d_logits": pd_cal_d, "pd_calib_c_logits": pd_cal_c, "pd_calib_y_d": pd_cal_yd, "pd_calib_y_c": pd_cal_yc,
        "pd_test_d_logits": pd_test_d, "pd_test_c_logits": pd_test_c, "pd_test_y_d": pd_test_yd, "pd_test_y_c": pd_test_yc,
        "pv_test_d_logits": pv_test_d, "pv_test_c_logits": pv_test_c, "pv_test_y_d": pv_test_yd, "pv_test_y_c": pv_test_yc,
        "ood_suite_names": [],
    }


def _load_bundle(bundle_path: Path, ckpt_path: Path, eval_from_ckpt: bool) -> dict[str, Any]:
    if not eval_from_ckpt and bundle_path.is_file():
        npz = np.load(bundle_path, allow_pickle=False)
        data: dict[str, Any] = {k: npz[k] for k in npz.files}
        data["ood_suite_names"] = [str(s) for s in data["ood_suite_names"].tolist()]
        return data
    return _load_from_checkpoint_splits(ckpt_path)


def tune_raps_on_val(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    alpha: float = 0.05,
    randomized: bool = False,
) -> dict[str, Any]:
    """Tune RAPS (k_reg, lambda) strictly on PlantDoc-Val via 5-fold stratified CV."""
    k_grid = [1, 2, 3, 5, 8, 10]
    lam_grid = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(val_probs, val_y))

    candidates = []
    for k_reg in k_grid:
        for lam in lam_grid:
            fold_covs = []
            fold_sizes = []
            for tr_idx, te_idx in folds:
                q_hat = raps_calibrate(
                    val_probs[tr_idx],
                    val_y[tr_idx],
                    alpha=alpha,
                    k_reg=k_reg,
                    penalty_lambda=lam,
                    randomized=randomized,
                    seed=SEED,
                )
                psets = raps_predict(
                    val_probs[te_idx],
                    q_hat=q_hat,
                    k_reg=k_reg,
                    penalty_lambda=lam,
                    randomized=randomized,
                    seed=SEED,
                )
                for y_t, ps in zip(val_y[te_idx], psets, strict=True):
                    fold_covs.append(int(int(y_t) in ps))
                    fold_sizes.append(len(ps))
            oof_cov = float(np.mean(fold_covs))
            oof_size = float(np.mean(fold_sizes))
            candidates.append({
                "k_reg": int(k_reg),
                "lambda": float(lam),
                "oof_coverage": oof_cov,
                "oof_mean_set_size": oof_size,
            })

    target = 1.0 - alpha
    feasible = [c for c in candidates if c["oof_coverage"] >= target]
    if feasible:
        best = min(feasible, key=lambda c: (c["oof_mean_set_size"], -c["oof_coverage"], c["k_reg"], c["lambda"]))
    else:
        best = max(candidates, key=lambda c: (c["oof_coverage"], -c["oof_mean_set_size"]))

    return {
        "best": best,
        "tuning_split": "PlantDoc-Val (342, 5-fold stratified CV)",
        "target_alpha": float(alpha),
        "randomized": bool(randomized),
        "grid_size": len(candidates),
        "top5_feasible": sorted(feasible, key=lambda c: c["oof_mean_set_size"])[:5],
    }


def _plot_conformal_and_energy(
    pd_aps_sets: list[list[int]],
    pd_raps_sets: list[list[int]],
    pd_test_energies: np.ndarray,
    pv_test_energies: np.ndarray,
    ood_energy_map: dict[str, np.ndarray],
    tau_e: float,
    alpha_sweep_pd: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot 3-panel summary: (A) Coverage vs target, (B) APS vs RAPS set sizes, (C) Free Energy OOD."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: Empirical Coverage vs Target (1 - alpha) on blind PlantDoc/test
    ax1 = axes[0]
    targets = [r["target"] for r in alpha_sweep_pd]
    aps_cov = [r["aps"] for r in alpha_sweep_pd]
    aps_rand_cov = [r["aps_randomized"] for r in alpha_sweep_pd]
    raps_cov = [r["raps"] for r in alpha_sweep_pd]
    raps_rand_cov = [r["raps_randomized"] for r in alpha_sweep_pd]
    ax1.plot([0.75, 1.0], [0.75, 1.0], "k--", lw=1.2, label="Nominal (1 - α)")
    ax1.plot(targets, aps_cov, "o-", color="#2563eb", lw=2, label="APS (det.)")
    ax1.plot(targets, aps_rand_cov, "s--", color="#0ea5e9", lw=1.6, label="APS (rand.)")
    ax1.plot(targets, raps_cov, "^-", color="#16a34a", lw=2, label="RAPS (det.)")
    ax1.plot(targets, raps_rand_cov, "d--", color="#22c55e", lw=1.6, label="RAPS (rand.)")
    ax1.set_xlabel("Target Coverage (1 - α)", fontsize=10.5)
    ax1.set_ylabel("Empirical Coverage (PlantDoc/test)", fontsize=10.5)
    ax1.set_title("Conformal Coverage Guarantee (n=236)", fontsize=11, fontweight="bold")
    ax1.set_xlim(0.77, 0.98)
    ax1.set_ylim(0.75, 1.02)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Panel B: Set Size Distribution at alpha=0.05 (APS vs RAPS)
    ax2 = axes[1]
    aps_sizes = np.array([len(s) for s in pd_aps_sets])
    raps_sizes = np.array([len(s) for s in pd_raps_sets])
    bins = np.arange(1, max(int(aps_sizes.max()), int(raps_sizes.max())) + 2) - 0.5
    ax2.hist(aps_sizes, bins=bins, alpha=0.55, color="#2563eb", edgecolor="black", label=f"APS (mean={aps_sizes.mean():.2f})")
    ax2.hist(raps_sizes, bins=bins, alpha=0.55, color="#16a34a", edgecolor="black", label=f"RAPS (mean={raps_sizes.mean():.2f})")
    ax2.set_xlabel("Prediction Set Size |C(X)|", fontsize=10.5)
    ax2.set_ylabel("Test Leaf Count", fontsize=10.5)
    ax2.set_title("Prediction Set Sizing at α = 0.05", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.2)

    # Panel C: Helmholtz Free Energy Distribution (ID vs OOD)
    ax3 = axes[2]
    ax3.hist(pv_test_energies, bins=35, density=True, alpha=0.45, color="#16a34a", label=f"PV/test (μ={pv_test_energies.mean():.2f})")
    ax3.hist(pd_test_energies, bins=25, density=True, alpha=0.55, color="#0ea5e9", label=f"PD/test (μ={pd_test_energies.mean():.2f})")
    palette = {"cifar10_test": "#ef4444", "dtd_test": "#f59e0b", "svhn_test": "#8b5cf6", "synthetic_noise": "#6b7280"}
    for name, arr in ood_energy_map.items():
        ax3.hist(arr, bins=30, density=True, alpha=0.40, color=palette.get(name, "#ef4444"), label=f"{name} (μ={arr.mean():.2f})")
    ax3.axvline(tau_e, color="#111827", linestyle="--", lw=1.8, label=f"τ_E (95% Calib)={tau_e:.2f}")
    ax3.set_xlabel("Helmholtz Free Energy E(x; T=1)", fontsize=10.5)
    ax3.set_ylabel("Density", fontsize=10.5)
    ax3.set_title("Free Energy ID vs Non-Plant OOD", fontsize=11, fontweight="bold")
    ax3.legend(fontsize=7.8, loc="upper left")
    ax3.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-leakage conformal calibration & OOD benchmark.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE, help="Path to logits_eval_bundle.npz")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT, help="Checkpoint fallback path")
    parser.add_argument("--eval-from-checkpoint", action="store_true", help="Re-evaluate checkpoint instead of reading NPZ")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = _load_bundle(args.bundle, args.checkpoint, args.eval_from_checkpoint)

    # Validate expected split sizes (NEVER split PlantDoc/test!)
    n_pd_val = len(bundle["pd_val_y_d"])
    n_pd_cal = len(bundle["pd_calib_y_d"])
    n_pd_test = len(bundle["pd_test_y_d"])
    n_pv_test = len(bundle["pv_test_y_d"])
    expected_splits = {
        "PlantDoc-Val": (n_pd_val, 342),
        "PlantDoc-Calib": (n_pd_cal, 342),
        "PlantDoc/test": (n_pd_test, 236),
        "PlantVillage/test": (n_pv_test, 10709),
    }
    for split_label, (actual_n, expected_n) in expected_splits.items():
        if actual_n != expected_n:
            raise ValueError(f"Expected {split_label}={expected_n}, got {actual_n}")

    # 1. Fit Temperatures strictly on PlantDoc-Val (342)
    temp_d = fit_temperature(bundle["pd_val_d_logits"], bundle["pd_val_y_d"])
    temp_c = fit_temperature(bundle["pd_val_c_logits"], bundle["pd_val_y_c"])
    print(f"[Val n={n_pd_val}] Fitted Temperatures -> Disease T={temp_d:.4f}, Crop T_crop={temp_c:.4f}")

    def _joint_probs(d_logits: np.ndarray, c_logits: np.ndarray) -> np.ndarray:
        d_p = apply_temperature_scaling(d_logits, temp_d)
        c_p = apply_temperature_scaling(c_logits, temp_c)
        return compute_joint_probabilities_batch(d_p, c_p, CROP_IDX_LIST)

    pd_val_joint = _joint_probs(bundle["pd_val_d_logits"], bundle["pd_val_c_logits"])
    pd_cal_joint = _joint_probs(bundle["pd_calib_d_logits"], bundle["pd_calib_c_logits"])
    pd_test_joint = _joint_probs(bundle["pd_test_d_logits"], bundle["pd_test_c_logits"])
    pv_test_joint = _joint_probs(bundle["pv_test_d_logits"], bundle["pv_test_c_logits"])

    # 2. Tune RAPS (k_reg, lambda) strictly on PlantDoc-Val (342)
    raps_det_tuning = tune_raps_on_val(pd_val_joint, bundle["pd_val_y_d"], alpha=0.05, randomized=False)
    raps_rand_tuning = tune_raps_on_val(pd_val_joint, bundle["pd_val_y_d"], alpha=0.05, randomized=True)
    k_reg_det = raps_det_tuning["best"]["k_reg"]
    lam_det = raps_det_tuning["best"]["lambda"]
    k_reg_rand = raps_rand_tuning["best"]["k_reg"]
    lam_rand = raps_rand_tuning["best"]["lambda"]
    print(f"[Val n={n_pd_val}] RAPS det tuned: k_reg={k_reg_det}, lambda={lam_det}")
    print(f"[Val n={n_pd_val}] RAPS rand tuned: k_reg={k_reg_rand}, lambda={lam_rand}")

    # 3. Calibrate q_hat strictly on PlantDoc-Calib (342) and evaluate on blind Test splits
    conformal_by_alpha: dict[str, Any] = {}
    alpha_sweep_pd = []
    pd_aps_sets_05: list[list[int]] = []
    pd_raps_sets_05: list[list[int]] = []

    for alpha in ALPHAS:
        a_key = f"alpha_{alpha:.2f}"
        y_cal = bundle["pd_calib_y_d"]
        y_pd_te = bundle["pd_test_y_d"]
        y_pv_te = bundle["pv_test_y_d"]

        q_thr = conformal_calibrate(pd_cal_joint, y_cal, alpha=alpha)
        q_aps = aps_calibrate(pd_cal_joint, y_cal, alpha=alpha)
        q_aps_rand = raps_calibrate(pd_cal_joint, y_cal, alpha=alpha, k_reg=0, penalty_lambda=0.0, randomized=True, seed=SEED)
        q_raps = raps_calibrate(pd_cal_joint, y_cal, alpha=alpha, k_reg=k_reg_det, penalty_lambda=lam_det, randomized=False, seed=SEED)
        q_raps_rand = raps_calibrate(pd_cal_joint, y_cal, alpha=alpha, k_reg=k_reg_rand, penalty_lambda=lam_rand, randomized=True, seed=SEED)

        methods_spec = [
            ("thr", q_thr, conformal_predict(pd_test_joint, q_thr), conformal_predict(pv_test_joint, q_thr)),
            ("aps", q_aps, aps_predict(pd_test_joint, q_aps), aps_predict(pv_test_joint, q_aps)),
            (
                "aps_randomized",
                q_aps_rand,
                raps_predict(pd_test_joint, q_aps_rand, k_reg=0, penalty_lambda=0.0, randomized=True, seed=SEED),
                raps_predict(pv_test_joint, q_aps_rand, k_reg=0, penalty_lambda=0.0, randomized=True, seed=SEED),
            ),
            (
                "raps",
                q_raps,
                raps_predict(pd_test_joint, q_raps, k_reg=k_reg_det, penalty_lambda=lam_det, randomized=False, seed=SEED),
                raps_predict(pv_test_joint, q_raps, k_reg=k_reg_det, penalty_lambda=lam_det, randomized=False, seed=SEED),
            ),
            (
                "raps_randomized",
                q_raps_rand,
                raps_predict(pd_test_joint, q_raps_rand, k_reg=k_reg_rand, penalty_lambda=lam_rand, randomized=True, seed=SEED),
                raps_predict(pv_test_joint, q_raps_rand, k_reg=k_reg_rand, penalty_lambda=lam_rand, randomized=True, seed=SEED),
            ),
        ]

        pd_eval_methods: dict[str, Any] = {}
        pv_eval_methods: dict[str, Any] = {}
        for m_name, q_val, pd_sets, pv_sets in methods_spec:
            pd_res = evaluate_prediction_sets(
                pd_sets, pd_test_joint, y_pd_te, q_val, alpha, m_name, CLASS_TO_CROP_IDX, CROPS_14
            )
            pv_res = evaluate_prediction_sets(
                pv_sets, pv_test_joint, y_pv_te, q_val, alpha, m_name, CLASS_TO_CROP_IDX, CROPS_14
            )
            if m_name.startswith("raps"):
                k_u = k_reg_rand if "randomized" in m_name else k_reg_det
                l_u = lam_rand if "randomized" in m_name else lam_det
                pd_res["k_reg"] = int(k_u)
                pd_res["lambda"] = float(l_u)
                pv_res["k_reg"] = int(k_u)
                pv_res["lambda"] = float(l_u)
            pd_eval_methods[m_name] = pd_res
            pv_eval_methods[m_name] = pv_res

            if abs(alpha - 0.05) < 1e-9 and m_name == "aps":
                pd_aps_sets_05 = pd_sets
            if abs(alpha - 0.05) < 1e-9 and m_name == "raps":
                pd_raps_sets_05 = pd_sets

        alpha_sweep_pd.append({
            "target": float(1.0 - alpha),
            "aps": pd_eval_methods["aps"]["empirical_coverage"],
            "aps_randomized": pd_eval_methods["aps_randomized"]["empirical_coverage"],
            "raps": pd_eval_methods["raps"]["empirical_coverage"],
            "raps_randomized": pd_eval_methods["raps_randomized"]["empirical_coverage"],
        })

        conformal_by_alpha[a_key] = {
            "alpha": float(alpha),
            "target_coverage": float(1.0 - alpha),
            "plantdoc_test": pd_eval_methods,
            "plantvillage_test": pv_eval_methods,
        }

    # 4. Pre-committed 95th-percentile Energy OOD Threshold on PlantDoc-Calib (342)
    pd_cal_energies = compute_energy_scores(bundle["pd_calib_d_logits"], temperature=1.0)
    tau_e = float(np.percentile(pd_cal_energies, 95.0))
    pd_test_energies = compute_energy_scores(bundle["pd_test_d_logits"], temperature=1.0)
    pv_test_energies = compute_energy_scores(bundle["pv_test_d_logits"], temperature=1.0)

    # MSP baseline (higher score = OOD, i.e., 1 - max softmax prob)
    def _msp_ood_score(d_logits: np.ndarray) -> np.ndarray:
        p = apply_temperature_scaling(d_logits, 1.0)
        return 1.0 - np.max(p, axis=1)

    tau_msp = float(np.percentile(_msp_ood_score(bundle["pd_calib_d_logits"]), 95.0))
    pd_test_msp = _msp_ood_score(bundle["pd_test_d_logits"])
    pv_test_msp = _msp_ood_score(bundle["pv_test_d_logits"])

    ood_suites_vs_pd: dict[str, Any] = {}
    ood_suites_vs_pv: dict[str, Any] = {}
    msp_vs_pd: dict[str, Any] = {}
    msp_vs_pv: dict[str, Any] = {}
    ood_energy_map: dict[str, np.ndarray] = {}

    for suite_name in bundle["ood_suite_names"]:
        ood_d = bundle[f"ood_{suite_name}_d_logits"]
        ood_e = compute_energy_scores(ood_d, temperature=1.0)
        ood_energy_map[suite_name] = ood_e
        ood_suites_vs_pd[suite_name] = bootstrap_ood_metrics(
            pd_test_energies, ood_e, tau_threshold=tau_e, n_bootstrap=2000, seed=SEED
        )
        ood_suites_vs_pv[suite_name] = bootstrap_ood_metrics(
            pv_test_energies, ood_e, tau_threshold=tau_e, n_bootstrap=2000, seed=SEED
        )

        ood_msp = _msp_ood_score(ood_d)
        msp_vs_pd[suite_name] = bootstrap_ood_metrics(
            pd_test_msp, ood_msp, tau_threshold=tau_msp, n_bootstrap=2000, seed=SEED
        )
        msp_vs_pv[suite_name] = bootstrap_ood_metrics(
            pv_test_msp, ood_msp, tau_threshold=tau_msp, n_bootstrap=2000, seed=SEED
        )

    # Manifest sha256 from extended_summary / checkpoint
    ext_summary_path = OUTPUT_DIR / "extended_summary.json"
    manifest_sha = ""
    if ext_summary_path.is_file():
        manifest_sha = json.loads(ext_summary_path.read_text(encoding="utf-8")).get("manifest_sha256", "")

    primary_aps = conformal_by_alpha["alpha_0.05"]["plantdoc_test"]["aps"]
    primary_raps = conformal_by_alpha["alpha_0.05"]["plantdoc_test"]["raps"]

    # Save calibration_config.json (compatible with PlantDiagnosticEngine & web_app)
    cal_config = {
        "temperature": float(temp_d),
        "crop_temperature": float(temp_c),
        "q_hat": float(primary_aps["q_hat"]),
        "energy_threshold": float(tau_e),
        "conformal_method": "aps",
        "alpha": 0.05,
        "temperature_fit_split": "PlantDoc-Val (342)",
        "conformal_calib_split": "PlantDoc-Calib (342)",
        "manifest_sha256": manifest_sha,
        "aps_q_hat_by_alpha": {
            "0.05": float(conformal_by_alpha["alpha_0.05"]["plantdoc_test"]["aps"]["q_hat"]),
            "0.10": float(conformal_by_alpha["alpha_0.10"]["plantdoc_test"]["aps"]["q_hat"]),
            "0.20": float(conformal_by_alpha["alpha_0.20"]["plantdoc_test"]["aps"]["q_hat"]),
        },
        "raps": {
            "k_reg": int(k_reg_det),
            "lambda": float(lam_det),
            "q_hat_by_alpha": {
                "0.05": float(conformal_by_alpha["alpha_0.05"]["plantdoc_test"]["raps"]["q_hat"]),
                "0.10": float(conformal_by_alpha["alpha_0.10"]["plantdoc_test"]["raps"]["q_hat"]),
                "0.20": float(conformal_by_alpha["alpha_0.20"]["plantdoc_test"]["raps"]["q_hat"]),
            },
        },
    }
    (OUTPUT_DIR / "calibration_config.json").write_text(json.dumps(cal_config, indent=2) + "\n", encoding="utf-8")

    # Save conformal_calibration_results.json
    conformal_results = {
        "protocol": "zero_leakage_split_conformal_v3",
        "manifest_sha256": manifest_sha,
        "splits": {
            "temperature_and_raps_tuning": "PlantDoc-Val (342)",
            "conformal_and_energy_calib": "PlantDoc-Calib (342)",
            "plantdoc_blind_test": f"PlantDoc/test ({n_pd_test}, 27 present classes)",
            "plantvillage_blind_test": f"PlantVillage/test ({n_pv_test}, 38 classes)",
        },
        "temperature": float(temp_d),
        "crop_temperature": float(temp_c),
        "energy_threshold": float(tau_e),
        "raps_tuning_det": raps_det_tuning,
        "raps_tuning_randomized": raps_rand_tuning,
        # Top-level summary fields for primary alpha=0.05 APS & RAPS on PlantDoc/test
        "alpha": 0.05,
        "target_coverage": 0.95,
        "q_hat_aps": float(primary_aps["q_hat"]),
        "empirical_coverage_aps": float(primary_aps["empirical_coverage"]),
        "mean_set_size_aps": float(primary_aps["mean_set_size"]),
        "q_hat_raps": float(primary_raps["q_hat"]),
        "empirical_coverage_raps": float(primary_raps["empirical_coverage"]),
        "mean_set_size_raps": float(primary_raps["mean_set_size"]),
        "by_alpha": conformal_by_alpha,
    }
    (OUTPUT_DIR / "conformal_calibration_results.json").write_text(
        json.dumps(conformal_results, indent=2) + "\n", encoding="utf-8"
    )

    # Save ood_benchmark_results.json
    ood_results = {
        "protocol": "helmholtz_free_energy_oe_cifar100_85",
        "manifest_sha256": manifest_sha,
        "energy_calib_split": f"PlantDoc-Calib (n={n_pd_cal})",
        "energy_threshold_tau_e": float(tau_e),
        "energy_percentile": 95.0,
        "n_bootstrap": 2000,
        "seed": SEED,
        "ood_suite_names": bundle["ood_suite_names"],
        "energy_vs_plantdoc_test": ood_suites_vs_pd,
        "energy_vs_plantvillage_test": ood_suites_vs_pv,
        "energy_macro_vs_pd_test": {
            "auroc": float(np.mean([m["auroc"] for m in ood_suites_vs_pd.values()])) if ood_suites_vs_pd else None,
            "aupr_ood": float(np.mean([m["aupr_ood"] for m in ood_suites_vs_pd.values()])) if ood_suites_vs_pd else None,
            "fpr95": float(np.mean([m["fpr95"] for m in ood_suites_vs_pd.values()])) if ood_suites_vs_pd else None,
            "id_tpr_at_tau_e": float(np.mean(pd_test_energies <= tau_e)),
            "mean_ood_fpr_at_tau_e": float(np.mean([m["ood_fpr_at_tau_e"] for m in ood_suites_vs_pd.values()])) if ood_suites_vs_pd else None,
        },
        "energy_macro_vs_pv_test": {
            "auroc": float(np.mean([m["auroc"] for m in ood_suites_vs_pv.values()])) if ood_suites_vs_pv else None,
            "aupr_ood": float(np.mean([m["aupr_ood"] for m in ood_suites_vs_pv.values()])) if ood_suites_vs_pv else None,
            "fpr95": float(np.mean([m["fpr95"] for m in ood_suites_vs_pv.values()])) if ood_suites_vs_pv else None,
            "id_tpr_at_tau_e": float(np.mean(pv_test_energies <= tau_e)),
            "mean_ood_fpr_at_tau_e": float(np.mean([m["ood_fpr_at_tau_e"] for m in ood_suites_vs_pv.values()])) if ood_suites_vs_pv else None,
        },
        "msp_baseline_vs_plantdoc_test": msp_vs_pd,
        "msp_baseline_vs_plantvillage_test": msp_vs_pv,
    }
    (OUTPUT_DIR / "ood_benchmark_results.json").write_text(
        json.dumps(ood_results, indent=2) + "\n", encoding="utf-8"
    )

    plot_path = OUTPUT_DIR / "conformal_coverage_plot.png"
    _plot_conformal_and_energy(
        pd_aps_sets_05,
        pd_raps_sets_05,
        pd_test_energies,
        pv_test_energies,
        ood_energy_map,
        tau_e,
        alpha_sweep_pd,
        plot_path,
    )

    print("\n================ CONFORMAL & OOD SUMMARY (BLIND TEST) ================")
    print(f"Temperatures (Val):    T_d={temp_d:.4f}, T_c={temp_c:.4f}")
    print(f"Energy tau_E (Calib):  {tau_e:.4f}")
    for alpha in ALPHAS:
        a_key = f"alpha_{alpha:.2f}"
        for m in ("thr", "aps", "aps_randomized", "raps", "raps_randomized"):
            r = conformal_by_alpha[a_key]["plantdoc_test"][m]
            print(
                f"  PD/test α={alpha:.2f} {m:<15} q={r['q_hat']:.4f} "
                f"cov={r['empirical_coverage']*100:5.2f}% size={r['mean_set_size']:5.2f} "
                f"sing={r['singleton_rate']*100:5.1f}%"
            )
    for s_name, m in ood_suites_vs_pd.items():
        print(
            f"  OOD {s_name:<16} vs PD/test: AUROC={m['auroc']:.4f} "
            f"[{m['auroc_ci95'][0]:.4f}, {m['auroc_ci95'][1]:.4f}] "
            f"FPR95={m['fpr95']*100:5.2f}% OOD-FPR@tauE={m['ood_fpr_at_tau_e']*100:5.2f}%"
        )
    print(f"✅ Saved calibration_config, conformal_calibration_results, ood_benchmark_results, and {plot_path.name}")


if __name__ == "__main__":
    main()
