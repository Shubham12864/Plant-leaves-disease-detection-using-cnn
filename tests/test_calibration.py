import numpy as np
import pytest

from plant_disease.calibration import (
    apply_temperature_scaling,
    aps_calibrate,
    aps_predict,
    brier_score,
    compute_energy_scores,
    conformal_calibrate,
    conformal_predict,
    evaluate_aps_safety,
    evaluate_conformal_safety,
    evaluate_ood_detection,
    expected_calibration_error,
    fit_temperature,
    maximum_calibration_error,
    reliability_bins,
    selective_risk_coverage,
    summarise,
    to_markdown_table,
)


def _one_hot(labels, n_classes=3):
    probs = np.zeros((len(labels), n_classes))
    probs[np.arange(len(labels)), labels] = 1.0
    return probs


def test_ece_is_zero_for_confident_and_correct_predictions():
    y = np.array([0, 1, 2, 1])
    assert expected_calibration_error(_one_hot(y), y) == pytest.approx(0.0)


def test_ece_is_high_for_confident_and_wrong_predictions():
    y = np.array([0, 1, 2, 1])
    wrong = _one_hot((y + 1) % 3)
    assert expected_calibration_error(wrong, y) == pytest.approx(1.0)


def test_ece_stays_within_unit_interval_on_random_input():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(5), size=200)
    y = rng.integers(0, 5, size=200)
    assert 0.0 <= expected_calibration_error(probs, y) <= 1.0
    assert 0.0 <= maximum_calibration_error(probs, y) <= 1.0


def test_ece_rejects_an_empty_set():
    with pytest.raises(ValueError):
        expected_calibration_error(np.zeros((0, 3)), np.array([], dtype=int))


def test_reliability_bins_cover_every_sample_once():
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.ones(4), size=50)
    y = rng.integers(0, 4, size=50)
    bins = reliability_bins(probs, y, n_bins=10)
    assert len(bins) == 10
    assert sum(b.count for b in bins) == 50


def test_brier_score_bounds():
    y = np.array([0, 1, 2])
    assert brier_score(_one_hot(y), y) == pytest.approx(0.0)
    assert brier_score(_one_hot((y + 1) % 3), y) == pytest.approx(2.0)


def test_selective_risk_coverage_drops_coverage_as_threshold_rises():
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.55, 0.45], [0.2, 0.8]])
    y = np.array([0, 0, 1, 1])
    rows = selective_risk_coverage(probs, y, thresholds=[0.0, 0.7, 0.99])
    assert rows[0]["coverage"] == pytest.approx(1.0)
    assert rows[1]["coverage"] == pytest.approx(0.5)
    assert rows[2]["coverage"] == pytest.approx(0.0)
    assert np.isnan(rows[2]["selective_accuracy"])


def test_summarise_and_markdown_table_agree_on_bin_count():
    rng = np.random.default_rng(2)
    probs = rng.dirichlet(np.ones(3), size=40)
    y = rng.integers(0, 3, size=40)
    summary = summarise(probs, y, n_bins=5)
    assert summary["n_bins"] == 5
    assert {"ece", "mce", "brier"} <= set(summary)
    table = to_markdown_table(reliability_bins(probs, y, n_bins=5))
    assert len(table.splitlines()) == 2 + 5


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(42)
    n, c = 400, 6
    y_true = rng.integers(0, c, size=n)
    base_logits = rng.normal(0.0, 1.0, size=(n, c))
    base_logits[np.arange(n), y_true] += 1.4
    # Overconfident logits (multiplied by 4.0)
    overconfident_logits = base_logits * 4.0

    raw_probs = apply_temperature_scaling(overconfident_logits, temperature=1.0)
    raw_ece = expected_calibration_error(raw_probs, y_true)

    temp = fit_temperature(overconfident_logits[:200], y_true[:200])
    assert temp > 1.5

    scaled_probs = apply_temperature_scaling(overconfident_logits[200:], temperature=temp)
    scaled_ece = expected_calibration_error(scaled_probs, y_true[200:])
    assert scaled_ece < raw_ece


def test_aps_conformal_calibration_and_safety():
    rng = np.random.default_rng(7)
    n, c = 400, 8
    y = rng.integers(0, c, size=n)
    logits = rng.normal(0.0, 0.8, size=(n, c))
    logits[np.arange(n), y] += 2.4
    probs = apply_temperature_scaling(logits, temperature=1.0)

    calib_p, calib_y = probs[:200], y[:200]
    test_p, test_y = probs[200:], y[200:]

    q_hat = aps_calibrate(calib_p, calib_y, alpha=0.10)
    assert 0.0 < q_hat <= 1.0

    pred_sets = aps_predict(test_p, q_hat)
    assert len(pred_sets) == 200
    assert all(len(s) >= 1 for s in pred_sets)

    class_to_crop = {i: i // 2 for i in range(c)}
    summary = evaluate_aps_safety(
        calib_p,
        calib_y,
        test_p,
        test_y,
        test_logits=logits[200:],
        alpha=0.10,
        class_to_crop=class_to_crop,
    )
    assert summary["method"] == "aps"
    assert summary["empirical_coverage"] >= 0.84  # finite-sample 90% target
    assert 1.0 <= summary["mean_set_size"] <= c
    assert 0.0 <= summary["set_taxonomic_consistency"] <= 1.0
    assert "mean_energy" in summary

    # Backward-compatible THR wrapper remains intact
    thr_summary = evaluate_conformal_safety(calib_p, calib_y, test_p, test_y, alpha=0.10)
    assert thr_summary["method"] == "thr"
    assert len(conformal_predict(test_p, conformal_calibrate(calib_p, calib_y, alpha=0.10))) == 200


def test_ood_detection_metrics():
    rng = np.random.default_rng(11)
    id_logits = rng.normal(0.0, 0.5, size=(100, 38))
    id_logits[:, 0] += 8.5  # strong ID class -> low free energy (~ -8.5)
    ood_logits = rng.normal(0.0, 0.2, size=(100, 38))  # uniform uncertainty -> higher energy (~ -3.6)

    id_e = compute_energy_scores(id_logits)
    ood_e = compute_energy_scores(ood_logits)
    assert id_e.mean() < ood_e.mean()

    report = evaluate_ood_detection(id_logits, ood_logits)
    assert report["auroc"] == pytest.approx(1.0)
    assert report["fpr_at_95_tpr"] == pytest.approx(0.0)
    assert report["id_energy_mean"] < report["ood_energy_mean"]
    assert report["id_energy_mean"] < report["energy_threshold"] < report["ood_energy_mean"]
    assert report["id_tpr_at_threshold"] >= 0.90
    assert report["ood_fpr_at_threshold"] == pytest.approx(0.0)
