"""Confidence calibration diagnostics.

The project plan lists ``calibration`` as a required metric but nothing computed
it. This module provides the standard set so the report can state a measured
value instead of claiming calibrated confidence without evidence.

Definitions used here
---------------------
ECE (expected calibration error)
    Bin predictions by top-1 confidence, then average |accuracy - confidence|
    weighted by bin population. Lower is better; 0 is perfect calibration.
MCE (maximum calibration error)
    The worst single bin. Useful because ECE can hide one badly calibrated bin.
Brier score
    Mean squared error between the predicted probability vector and the one-hot
    label. Lower is better. Rewards both calibration and sharpness.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


@dataclass
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float


def reliability_bins(probabilities: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> list[ReliabilityBin]:
    """Bin predictions by top-1 confidence for a reliability diagram."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[ReliabilityBin] = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > low) & (confidence <= high)
        count = int(mask.sum())
        bins.append(
            ReliabilityBin(
                lower=float(low),
                upper=float(high),
                count=count,
                mean_confidence=float(confidence[mask].mean()) if count else 0.0,
                accuracy=float(correct[mask].mean()) if count else 0.0,
            )
        )
    return bins


def expected_calibration_error(probabilities: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    total = len(y_true)
    if total == 0:
        raise ValueError("Cannot compute calibration on an empty set")
    return sum(bin_.count / total * abs(bin_.accuracy - bin_.mean_confidence) for bin_ in reliability_bins(probabilities, y_true, n_bins))


def maximum_calibration_error(probabilities: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    gaps = [abs(b.accuracy - b.mean_confidence) for b in reliability_bins(probabilities, y_true, n_bins) if b.count]
    return float(max(gaps)) if gaps else 0.0


def brier_score(probabilities: np.ndarray, y_true: np.ndarray) -> float:
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def selective_risk_coverage(probabilities: np.ndarray, y_true: np.ndarray, thresholds=None) -> list[dict]:
    """Accuracy retained when predictions below a confidence threshold abstain.

    This is the straightforward version of the ``selective_risk_coverage`` metric
    in ``configs/data_contract.yaml``: for each threshold, how much of the set is
    answered and how accurate those answers are.
    """
    if thresholds is None:
        thresholds = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    rows = []
    for threshold in thresholds:
        answered = confidence >= threshold
        coverage = float(answered.mean())
        accuracy = float(correct[answered].mean()) if answered.any() else float("nan")
        rows.append({"threshold": float(threshold), "coverage": coverage, "selective_accuracy": accuracy})
    return rows


def summarise(probabilities: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> dict:
    """All calibration numbers in one dict, ready for JSON."""
    confidence = probabilities.max(axis=1)
    return {
        "ece": expected_calibration_error(probabilities, y_true, n_bins),
        "mce": maximum_calibration_error(probabilities, y_true, n_bins),
        "brier": brier_score(probabilities, y_true),
        "mean_confidence": float(confidence.mean()),
        "median_confidence": float(np.median(confidence)),
        "fraction_below_0_5": float((confidence < 0.5).mean()),
        "fraction_below_0_8": float((confidence < 0.8).mean()),
        "n_bins": n_bins,
    }


def to_markdown_table(bins: list[ReliabilityBin]) -> str:
    """Reliability bins as a markdown table for the report."""
    lines = ["| Bin | Count | Mean confidence | Accuracy | Gap |", "|---|---:|---:|---:|---:|"]
    for bin_ in bins:
        lines.append(
            f"| {bin_.lower:.2f}-{bin_.upper:.2f} | {bin_.count} | "
            f"{bin_.mean_confidence:.3f} | {bin_.accuracy:.3f} | {abs(bin_.accuracy - bin_.mean_confidence):.3f} |"
        )
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Temperature Scaling, Energy-Based OOD Detection & Split Conformal Prediction
# -----------------------------------------------------------------------------


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last dimension."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply post-hoc temperature scaling to raw logits and return probabilities.

    Args:
        logits: 1D (C,) or 2D (N, C) raw classification logits.
        temperature: Positive temperature scalar T > 0.
    """
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D logits array, got {arr.shape}")
    return _softmax_np(arr / float(temperature))


def fit_temperature(
    val_logits: np.ndarray,
    val_y_true: np.ndarray,
    bounds: tuple[float, float] = (0.05, 10.0),
) -> float:
    """Fit optimal scalar temperature T via NLL minimization on validation logits.

    Reference:
        Guo et al., "On Calibration of Modern Neural Networks", ICML 2017.
    """
    logits = np.asarray(val_logits, dtype=np.float64)
    y_true = np.asarray(val_y_true, dtype=np.int64)
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits array (N, C), got {logits.shape}")
    if len(logits) == 0 or len(logits) != len(y_true):
        raise ValueError(f"Mismatched or empty inputs: logits={logits.shape}, y_true={y_true.shape}")

    row_idx = np.arange(len(y_true))

    def _nll(temp: float) -> float:
        scaled = logits / temp
        max_val = np.max(scaled, axis=1, keepdims=True)
        lse = max_val.squeeze(1) + np.log(np.sum(np.exp(scaled - max_val), axis=1))
        return float(np.mean(lse - scaled[row_idx, y_true]))

    res = minimize_scalar(_nll, bounds=bounds, method="bounded")
    return float(res.x)


def compute_energy_scores(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute Helmholtz free energy scores from raw classification logits.

    Reference:
        Liu et al., "Energy-based Out-of-distribution Detection", NeurIPS 2020.

    Unlike softmax probabilities which are constrained to sum to 1.0 (causing
    high-confidence hallucinations on foreign objects), energy is unconstrained
    and maps directly to the data density. In-distribution crop leaves produce
    low energy (high negative values), while non-plant clutter and unseen weeds
    produce significantly higher energy.
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D logits array (N, C), got {arr.shape}")
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be positive, got {temperature}")
    scaled = arr / temperature
    # Stable LogSumExp computation: max + log(sum(exp(x - max)))
    max_val = np.max(scaled, axis=1, keepdims=True)
    lse = max_val.squeeze(1) + np.log(np.sum(np.exp(scaled - max_val), axis=1))
    return -temperature * lse


def conformal_calibrate(val_probs: np.ndarray, val_y_true: np.ndarray, alpha: float = 0.05) -> float:
    """Compute Thresholded / LAC Split Conformal quantile q_hat (method='thr').

    Uses the naive threshold non-conformity score ``s(x, y) = 1 - P(y | x)``
    (Least Ambiguous Set-Valued Classifier / THR). Kept for backward compatibility;
    for Adaptive Prediction Sets (APS), use :func:`aps_calibrate`.
    """
    n = len(val_y_true)
    if n == 0:
        raise ValueError("Cannot calibrate conformal prediction on empty validation set")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    # Non-conformity score: 1 - P(true class)
    true_probs = val_probs[np.arange(n), val_y_true]
    nonconformity_scores = 1.0 - true_probs

    # Conformal quantile adjustment: ceil((n + 1) * (1 - alpha)) / n
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    q_hat = float(np.quantile(nonconformity_scores, level, method="higher" if hasattr(np, "quantile") else "linear"))
    return q_hat


def conformal_predict(probabilities: np.ndarray, q_hat: float) -> list[list[int]]:
    """Generate THR prediction sets C(x) with statistical coverage guarantee (method='thr').

    A class c is included in C(x) if and only if ``P(c | x) >= 1 - q_hat``.
    """
    threshold = 1.0 - q_hat
    prediction_sets = []
    for probs in probabilities:
        included = np.where(probs >= threshold)[0].tolist()
        prediction_sets.append(included)
    return prediction_sets


def evaluate_conformal_safety(
    val_probs: np.ndarray,
    val_y_true: np.ndarray,
    test_probs: np.ndarray,
    test_y_true: np.ndarray,
    test_logits: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    energy_percentile: float = 95.0,
) -> dict[str, Any]:
    """Evaluate Thresholded (method='thr') Conformal coverage and Energy summary.

    Kept for backward compatibility with THR tests; for APS evaluation matching
    runtime and web inference, use :func:`evaluate_aps_safety`.
    """
    q_hat = conformal_calibrate(val_probs, val_y_true, alpha=alpha)
    pred_sets = conformal_predict(test_probs, q_hat)

    # 1. Measure empirical coverage on test set
    n_test = len(test_y_true)
    covered = sum(int(test_y_true[i]) in pred_sets[i] for i in range(n_test))
    empirical_coverage = float(covered / n_test) if n_test > 0 else 0.0

    # 2. Set size distribution
    set_sizes = [len(s) for s in pred_sets]
    mean_set_size = float(np.mean(set_sizes)) if set_sizes else 0.0
    singleton_fraction = float(np.mean([s == 1 for s in set_sizes])) if set_sizes else 0.0
    empty_fraction = float(np.mean([s == 0 for s in set_sizes])) if set_sizes else 0.0

    result: dict[str, Any] = {
        "method": "thr",
        "alpha": alpha,
        "q_hat": q_hat,
        "guaranteed_coverage": 1.0 - alpha,
        "empirical_test_coverage": empirical_coverage,
        "mean_set_size": mean_set_size,
        "singleton_fraction": singleton_fraction,
        "empty_set_fraction": empty_fraction,
    }

    # 3. Energy OOD evaluation if logits are provided
    if test_logits is not None:
        energies = compute_energy_scores(test_logits)
        result["mean_energy"] = float(np.mean(energies))
        result["std_energy"] = float(np.std(energies))
        result["energy_percentile_threshold"] = float(np.percentile(energies, energy_percentile))

    return result


def aps_calibrate(calib_probs: np.ndarray, calib_y_true: np.ndarray, alpha: float = 0.05) -> float:
    """Compute Adaptive Prediction Sets (APS) non-conformity quantile q_hat.

    Reference:
        Romano et al., "Classification with Valid and Adaptive Coverage", NeurIPS 2020.

    Uses the deterministic conservative cumulative-probability score matching
    ``PlantDiagnosticEngine`` and the offline web runtime identically: classes are
    ranked in descending probability order and the score is the cumulative probability
    mass up to and including the true label ``calib_y_true[i]``.
    """
    probs = np.asarray(calib_probs, dtype=np.float64)
    y_true = np.asarray(calib_y_true, dtype=np.int64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D probability array (N, C), got {probs.shape}")
    n = len(y_true)
    if n == 0 or len(probs) != n:
        raise ValueError(f"Mismatched or empty calibration inputs: probs={probs.shape}, y_true={y_true.shape}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        p = probs[i]
        sorted_idx = np.argsort(p)[::-1]
        cum_probs = np.cumsum(p[sorted_idx])
        rank = int(np.where(sorted_idx == y_true[i])[0][0])
        scores[i] = cum_probs[rank]

    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(scores, level, method="higher"))


def aps_predict(probabilities: np.ndarray, q_hat: float) -> list[list[int]]:
    """Generate APS prediction sets C(x) ordered by descending probability.

    Includes ranked classes greedily until cumulative probability reaches ``q_hat``,
    matching ``PlantDiagnosticEngine`` and the browser ONNX inference runtime.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim == 1:
        probs = probs[None, :]
    if probs.ndim != 2:
        raise ValueError(f"Expected 1D or 2D probabilities array, got {probs.shape}")

    prediction_sets: list[list[int]] = []
    for p in probs:
        sorted_idx = np.argsort(p)[::-1]
        cum_probs = np.cumsum(p[sorted_idx])
        cutoff = min(int(np.searchsorted(cum_probs, q_hat, side="left")), len(sorted_idx) - 1)
        prediction_sets.append(sorted_idx[: cutoff + 1].tolist())
    return prediction_sets


def evaluate_aps_safety(
    calib_probs: np.ndarray,
    calib_y_true: np.ndarray,
    test_probs: np.ndarray,
    test_y_true: np.ndarray,
    test_logits: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    class_to_crop: Optional[Sequence[int] | dict[int, int]] = None,
) -> dict[str, Any]:
    """Evaluate split APS conformal prediction coverage, set sizing, and consistency."""
    q_hat = aps_calibrate(calib_probs, calib_y_true, alpha=alpha)
    probs = np.asarray(test_probs, dtype=np.float64)
    y_true = np.asarray(test_y_true, dtype=np.int64)
    pred_sets = aps_predict(probs, q_hat)

    n_test = len(y_true)
    covered = sum(int(y_true[i]) in pred_sets[i] for i in range(n_test))
    empirical_coverage = float(covered / n_test) if n_test > 0 else 0.0

    set_sizes = np.array([len(s) for s in pred_sets], dtype=np.int64)
    singleton_mask = set_sizes == 1
    y_pred_top1 = np.argmax(probs, axis=1) if n_test > 0 else np.array([], dtype=np.int64)
    selective_singleton = (
        float(np.mean(y_pred_top1[singleton_mask] == y_true[singleton_mask]))
        if np.any(singleton_mask)
        else None
    )

    result: dict[str, Any] = {
        "method": "aps",
        "alpha": float(alpha),
        "q_hat": float(q_hat),
        "target_coverage": float(1.0 - alpha),
        "guaranteed_coverage": float(1.0 - alpha),
        "empirical_coverage": empirical_coverage,
        "empirical_test_coverage": empirical_coverage,
        "mean_set_size": float(np.mean(set_sizes)) if n_test > 0 else 0.0,
        "median_set_size": float(np.median(set_sizes)) if n_test > 0 else 0.0,
        "singleton_rate": float(np.mean(singleton_mask)) if n_test > 0 else 0.0,
        "empty_set_rate": float(np.mean(set_sizes == 0)) if n_test > 0 else 0.0,
        "selective_accuracy_singleton": selective_singleton,
    }

    if class_to_crop is not None and n_test > 0:
        non_empty = [s for s in pred_sets if len(s) > 0]
        if non_empty:
            consistent = sum(1 for s in non_empty if len({class_to_crop[idx] for idx in s}) <= 1)
            result["set_taxonomic_consistency"] = float(consistent / len(non_empty))
        else:
            result["set_taxonomic_consistency"] = 0.0

    if test_logits is not None:
        energies = compute_energy_scores(test_logits)
        result["mean_energy"] = float(np.mean(energies))
        result["std_energy"] = float(np.std(energies))

    return result


def evaluate_ood_detection(
    id_logits: np.ndarray,
    ood_logits: np.ndarray,
    temperature: float = 1.0,
    id_tpr_target: float = 0.95,
    calib_id_logits: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Evaluate Helmholtz free-energy OOD separation and calibrate percentile threshold.

    ID foliar leaves yield lower (more negative) free energy than OOD non-plant inputs.
    """
    id_energies = compute_energy_scores(id_logits, temperature=temperature)
    ood_energies = compute_energy_scores(ood_logits, temperature=temperature)
    if len(id_energies) == 0 or len(ood_energies) == 0:
        raise ValueError("Both id_logits and ood_logits must be non-empty")
    if not (0.0 < id_tpr_target < 1.0):
        raise ValueError(f"id_tpr_target must be in (0, 1), got {id_tpr_target}")

    y_ood = np.concatenate([np.zeros(len(id_energies), dtype=int), np.ones(len(ood_energies), dtype=int)])
    all_energies = np.concatenate([id_energies, ood_energies])

    auroc = float(roc_auc_score(y_ood, all_energies))
    aupr_ood = float(average_precision_score(y_ood, all_energies))

    # ID-positive convention: score = -energy is higher for ID foliage
    fpr_curve, tpr_curve, _ = roc_curve(1 - y_ood, -all_energies)
    valid_idx = np.where(tpr_curve >= id_tpr_target)[0]
    fpr_at_95_tpr = float(fpr_curve[valid_idx[0]]) if len(valid_idx) > 0 else 1.0

    ref_energies = (
        compute_energy_scores(calib_id_logits, temperature=temperature)
        if calib_id_logits is not None
        else id_energies
    )
    energy_threshold = float(np.percentile(ref_energies, id_tpr_target * 100.0))

    return {
        "auroc": auroc,
        "aupr_ood": aupr_ood,
        "fpr_at_95_tpr": fpr_at_95_tpr,
        "id_energy_mean": float(np.mean(id_energies)),
        "id_energy_std": float(np.std(id_energies)),
        "ood_energy_mean": float(np.mean(ood_energies)),
        "ood_energy_std": float(np.std(ood_energies)),
        "energy_threshold": energy_threshold,
        "id_tpr_target": float(id_tpr_target),
        "id_tpr_at_threshold": float(np.mean(id_energies <= energy_threshold)),
        "ood_fpr_at_threshold": float(np.mean(ood_energies <= energy_threshold)),
        "n_id": int(len(id_energies)),
        "n_ood": int(len(ood_energies)),
    }


def compute_joint_probabilities_batch(
    disease_probs: np.ndarray,
    crop_probs: np.ndarray,
    class_to_crop_idx: Sequence[int],
) -> np.ndarray:
    """Compute hierarchical joint probabilities P_joint(d) proportional to P(d|x) * P(crop(d)|x)."""
    d_arr = np.asarray(disease_probs, dtype=np.float64)
    c_arr = np.asarray(crop_probs, dtype=np.float64)
    if d_arr.ndim == 1:
        joint = d_arr * c_arr[list(class_to_crop_idx)]
        total = float(joint.sum())
        return joint / total if total > 0.0 else d_arr
    if d_arr.ndim != 2 or c_arr.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got disease={d_arr.shape}, crop={c_arr.shape}")
    joint = d_arr * c_arr[:, list(class_to_crop_idx)]
    sums = np.sum(joint, axis=1, keepdims=True)
    return np.where(sums > 0.0, joint / np.where(sums > 0.0, sums, 1.0), d_arr)


def adaptive_expected_calibration_error(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Equal-mass (quantile) adaptive ECE for small-sample evaluation stability."""
    probs = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(y_true, dtype=np.int64)
    total = len(targets)
    if total == 0:
        raise ValueError("Cannot compute adaptive ECE on an empty set")
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == targets).astype(np.float64)
    order = np.argsort(confidence, kind="mergesort")
    chunks = np.array_split(order, min(n_bins, total))
    ece = 0.0
    for idx in chunks:
        if len(idx) == 0:
            continue
        ece += (len(idx) / total) * abs(float(correct[idx].mean()) - float(confidence[idx].mean()))
    return float(ece)


def wilson_ci95(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Compute 95% Wilson binomial confidence interval [low, high]."""
    if total <= 0:
        return [0.0, 0.0]
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def raps_calibrate(
    calib_probs: np.ndarray,
    calib_y_true: np.ndarray,
    alpha: float = 0.05,
    k_reg: int = 5,
    penalty_lambda: float = 0.01,
    randomized: bool = False,
    seed: int = 42,
) -> float:
    """Compute RAPS (or randomized/deterministic APS when lambda=0) quantile q_hat.

    Reference:
        Angelopoulos et al., "Uncertainty Sets for Image Classifiers using Conformal Prediction", ICLR 2021.
    """
    probs = np.asarray(calib_probs, dtype=np.float64)
    y_true = np.asarray(calib_y_true, dtype=np.int64)
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D probability array (N, C), got {probs.shape}")
    n = len(y_true)
    if n == 0 or len(probs) != n:
        raise ValueError(f"Mismatched or empty calibration inputs: probs={probs.shape}, y_true={y_true.shape}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if k_reg < 0:
        raise ValueError(f"k_reg must be non-negative, got {k_reg}")
    if penalty_lambda < 0.0:
        raise ValueError(f"penalty_lambda must be non-negative, got {penalty_lambda}")

    rng = np.random.default_rng(seed)
    u_draws = rng.uniform(0.0, 1.0, size=n) if randomized else None
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        p = probs[i]
        sorted_idx = np.argsort(p)[::-1]
        sorted_p = p[sorted_idx]
        rank_0 = int(np.where(sorted_idx == y_true[i])[0][0])
        rank_1 = rank_0 + 1
        reg = penalty_lambda * max(0, rank_1 - k_reg)
        cum_before = float(np.sum(sorted_p[:rank_0]))
        if randomized and u_draws is not None:
            scores[i] = cum_before + float(u_draws[i]) * float(sorted_p[rank_0]) + reg
        else:
            scores[i] = cum_before + float(sorted_p[rank_0]) + reg

    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(scores, level, method="higher"))


def raps_predict(
    probabilities: np.ndarray,
    q_hat: float,
    k_reg: int = 5,
    penalty_lambda: float = 0.01,
    randomized: bool = False,
    seed: int = 42,
    disallow_zero_sets: bool = True,
) -> list[list[int]]:
    """Generate RAPS (or randomized/deterministic APS when lambda=0) prediction sets."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim == 1:
        probs = probs[None, :]
    if probs.ndim != 2:
        raise ValueError(f"Expected 1D or 2D probabilities array, got {probs.shape}")

    n, n_classes = probs.shape
    ranks_1 = np.arange(1, n_classes + 1)
    penalties = penalty_lambda * np.maximum(0, ranks_1 - k_reg)
    rng = np.random.default_rng(seed)
    u_draws = rng.uniform(0.0, 1.0, size=n) if randomized else None

    prediction_sets: list[list[int]] = []
    for i, p in enumerate(probs):
        sorted_idx = np.argsort(p)[::-1]
        sorted_p = p[sorted_idx]
        cum_probs = np.cumsum(sorted_p)
        if randomized and u_draws is not None:
            cum_before = np.concatenate(([0.0], cum_probs[:-1]))
            scores = cum_before + float(u_draws[i]) * sorted_p + penalties
            included_mask = scores <= q_hat
            if not np.any(included_mask):
                prediction_sets.append([int(sorted_idx[0])] if disallow_zero_sets else [])
            else:
                cutoff = int(np.max(np.where(included_mask)[0]))
                prediction_sets.append(sorted_idx[: cutoff + 1].tolist())
        else:
            scores = cum_probs + penalties
            cutoff = min(int(np.searchsorted(scores, q_hat, side="left")), n_classes - 1)
            prediction_sets.append(sorted_idx[: cutoff + 1].tolist())
    return prediction_sets


def evaluate_prediction_sets(
    pred_sets: Sequence[Sequence[int]],
    probabilities: np.ndarray,
    y_true: np.ndarray,
    q_hat: float,
    alpha: float,
    method: str,
    class_to_crop: Sequence[int] | dict[int, int],
    crop_names: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compute comprehensive split-conformal evaluation metrics including per-crop and size-stratified coverage."""
    probs = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(y_true, dtype=np.int64)
    n_test = len(targets)
    covered_flags = np.array([int(targets[i]) in pred_sets[i] for i in range(n_test)], dtype=np.int64)
    n_covered = int(covered_flags.sum())
    emp_cov = float(n_covered / n_test) if n_test > 0 else 0.0

    set_sizes = np.array([len(s) for s in pred_sets], dtype=np.int64)
    singleton_mask = set_sizes == 1
    y_pred_top1 = np.argmax(probs, axis=1) if n_test > 0 else np.array([], dtype=np.int64)
    selective_singleton = (
        float(np.mean(y_pred_top1[singleton_mask] == targets[singleton_mask]))
        if np.any(singleton_mask)
        else None
    )

    non_empty = [s for s in pred_sets if len(s) > 0]
    if non_empty:
        consistent = sum(1 for s in non_empty if len({class_to_crop[int(idx)] for idx in s}) <= 1)
        set_consistency = float(consistent / len(non_empty))
    else:
        set_consistency = 0.0

    size_buckets = [
        ("1", set_sizes == 1),
        ("2-3", (set_sizes >= 2) & (set_sizes <= 3)),
        ("4-8", (set_sizes >= 4) & (set_sizes <= 8)),
        (">8", set_sizes > 8),
    ]
    size_stratified: dict[str, Any] = {}
    for label, mask in size_buckets:
        cnt = int(mask.sum())
        size_stratified[label] = {
            "count": cnt,
            "fraction": float(cnt / n_test) if n_test > 0 else 0.0,
            "empirical_coverage": float(covered_flags[mask].mean()) if cnt > 0 else None,
        }

    true_crops = np.array([class_to_crop[int(y)] for y in targets], dtype=np.int64)
    per_crop_coverage: dict[str, Any] = {}
    crop_cov_values: list[float] = []
    for c_idx in sorted(set(true_crops.tolist())):
        mask = true_crops == c_idx
        c_cnt = int(mask.sum())
        c_cov = float(covered_flags[mask].mean()) if c_cnt > 0 else 0.0
        c_size = float(set_sizes[mask].mean()) if c_cnt > 0 else 0.0
        name = crop_names[c_idx] if crop_names is not None else str(c_idx)
        per_crop_coverage[name] = {
            "count": c_cnt,
            "coverage": c_cov,
            "mean_set_size": c_size,
        }
        crop_cov_values.append(c_cov)

    return {
        "method": method,
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "q_hat": float(q_hat),
        "n_eval": int(n_test),
        "empirical_coverage": emp_cov,
        "empirical_coverage_ci95": wilson_ci95(n_covered, n_test),
        "mean_set_size": float(np.mean(set_sizes)) if n_test > 0 else 0.0,
        "median_set_size": float(np.median(set_sizes)) if n_test > 0 else 0.0,
        "singleton_rate": float(np.mean(singleton_mask)) if n_test > 0 else 0.0,
        "empty_set_rate": float(np.mean(set_sizes == 0)) if n_test > 0 else 0.0,
        "set_taxonomic_consistency": set_consistency,
        "selective_accuracy_singleton": selective_singleton,
        "min_crop_coverage": float(min(crop_cov_values)) if crop_cov_values else 0.0,
        "per_crop_coverage": per_crop_coverage,
        "size_stratified_coverage": size_stratified,
    }


def _fast_auroc_from_scores(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Fast exact AUROC via Mann-Whitney U / rankdata (higher score = OOD)."""
    n_id = len(id_scores)
    n_ood = len(ood_scores)
    ranks = rankdata(np.concatenate((id_scores, ood_scores)), method="average")
    ood_rank_sum = float(np.sum(ranks[n_id:]))
    return float((ood_rank_sum - n_ood * (n_ood + 1) / 2.0) / (n_id * n_ood))


def _fast_fpr95_from_scores(id_scores: np.ndarray, ood_scores: np.ndarray, id_tpr_target: float = 0.95) -> float:
    """Exact FPR@95%TPR matching roc_curve(1 - y_ood, -scores) when higher score = OOD."""
    n_id = len(id_scores)
    k = max(0, min(n_id - 1, int(math.ceil(id_tpr_target * n_id)) - 1))
    thresh = float(np.partition(id_scores, k)[k])
    return float(np.mean(ood_scores <= thresh))


def bootstrap_ood_metrics(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    tau_threshold: float,
    n_bootstrap: int = 2000,
    seed: int = 42,
    id_tpr_target: float = 0.95,
) -> dict[str, Any]:
    """Compute OOD detection metrics (higher score = OOD) and 2,000-resample 95% bootstrap CIs."""
    id_arr = np.asarray(id_scores, dtype=np.float64)
    ood_arr = np.asarray(ood_scores, dtype=np.float64)
    n_id = len(id_arr)
    n_ood = len(ood_arr)
    if n_id == 0 or n_ood == 0:
        raise ValueError("id_scores and ood_scores must be non-empty")

    y_ood = np.concatenate((np.zeros(n_id, dtype=np.int64), np.ones(n_ood, dtype=np.int64)))
    all_scores = np.concatenate((id_arr, ood_arr))

    auroc = float(roc_auc_score(y_ood, all_scores))
    aupr_ood = float(average_precision_score(y_ood, all_scores))
    aupr_id = float(average_precision_score(1 - y_ood, -all_scores))
    fpr_curve, tpr_curve, _ = roc_curve(1 - y_ood, -all_scores)
    valid_idx = np.where(tpr_curve >= id_tpr_target)[0]
    fpr95 = float(fpr_curve[valid_idx[0]]) if len(valid_idx) > 0 else 1.0
    id_tpr_at_tau = float(np.mean(id_arr <= tau_threshold))
    ood_fpr_at_tau = float(np.mean(ood_arr <= tau_threshold))

    rng = np.random.default_rng(seed)
    boot_auroc = np.empty(n_bootstrap, dtype=np.float64)
    boot_aupr_ood = np.empty(n_bootstrap, dtype=np.float64)
    boot_fpr95 = np.empty(n_bootstrap, dtype=np.float64)
    boot_id_tpr = np.empty(n_bootstrap, dtype=np.float64)
    boot_ood_fpr = np.empty(n_bootstrap, dtype=np.float64)

    ranks_denom = np.arange(1, n_id + n_ood + 1, dtype=np.float64)
    k_95 = max(0, min(n_id - 1, int(math.ceil(id_tpr_target * n_id)) - 1))

    for b in range(n_bootstrap):
        id_b = id_arr[rng.integers(0, n_id, size=n_id)]
        ood_b = ood_arr[rng.integers(0, n_ood, size=n_ood)]
        boot_auroc[b] = _fast_auroc_from_scores(id_b, ood_b)
        boot_id_tpr[b] = float(np.mean(id_b <= tau_threshold))
        boot_ood_fpr[b] = float(np.mean(ood_b <= tau_threshold))
        thresh_95 = float(np.partition(id_b, k_95)[k_95])
        boot_fpr95[b] = float(np.mean(ood_b <= thresh_95))

        s_b = np.concatenate((id_b, ood_b))
        y_b = np.concatenate((np.zeros(n_id, dtype=np.int64), np.ones(n_ood, dtype=np.int64)))
        order = np.argsort(-s_b, kind="mergesort")
        y_sorted = y_b[order]
        tp = np.cumsum(y_sorted)
        prec = tp[y_sorted == 1] / ranks_denom[y_sorted == 1]
        boot_aupr_ood[b] = float(np.sum(prec) / n_ood)

    def _ci(arr: np.ndarray) -> list[float]:
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    id_q25, id_q50, id_q75 = np.percentile(id_arr, [25.0, 50.0, 75.0])
    ood_q25, ood_q50, ood_q75 = np.percentile(ood_arr, [25.0, 50.0, 75.0])

    return {
        "auroc": auroc,
        "auroc_ci95": _ci(boot_auroc),
        "aupr_ood": aupr_ood,
        "aupr_ood_ci95": _ci(boot_aupr_ood),
        "aupr_id": aupr_id,
        "fpr95": fpr95,
        "fpr95_ci95": _ci(boot_fpr95),
        "id_tpr_at_tau_e": id_tpr_at_tau,
        "id_tpr_at_tau_e_ci95": _ci(boot_id_tpr),
        "ood_fpr_at_tau_e": ood_fpr_at_tau,
        "ood_fpr_at_tau_e_ci95": _ci(boot_ood_fpr),
        "id_energy_mean": float(np.mean(id_arr)),
        "id_energy_std": float(np.std(id_arr)),
        "id_energy_iqr": [float(id_q25), float(id_q50), float(id_q75)],
        "id_energy_iqr_width": float(id_q75 - id_q25),
        "ood_energy_mean": float(np.mean(ood_arr)),
        "ood_energy_std": float(np.std(ood_arr)),
        "ood_energy_iqr": [float(ood_q25), float(ood_q50), float(ood_q75)],
        "ood_energy_iqr_width": float(ood_q75 - ood_q25),
        "n_id": int(n_id),
        "n_ood": int(n_ood),
        "n_bootstrap": int(n_bootstrap),
    }

