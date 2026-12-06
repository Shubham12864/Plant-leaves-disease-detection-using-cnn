#!/usr/bin/env python3
"""Export Unified Gated Plant CNN to ONNX (FP32, Full INT8, Web-Hybrid INT8) & Benchmark.

Performs:
1. PyTorch -> ONNX FP32 export (opset 18, single self-contained file, no loose .onnx.data).
2. Full Dynamic INT8 quantization (Linear + Conv -> unified_gated_plant_cnn_int8.onnx).
3. Web-Compatible Hybrid INT8 quantization (MatMul/Gemm only, Conv kept FP32 ->
   unified_gated_plant_cnn_web.onnx) so onnxruntime-web WASM SIMD executes cleanly
   without missing ConvInteger kernels.
4. Numerical & prediction parity verification (max_abs_diff, cosine_sim, top1_agreement,
   and full PlantDoc/test n=236 + PlantVillage/test stratified accuracy parity).
5. Real CPU latency benchmarking (intra_op_num_threads=1 and default multi-thread CPU,
   warmup >= 20, iterations >= 200) across PyTorch FP32, ONNX FP32, ONNX INT8, and ONNX Web-Hybrid INT8.
6. Availability check for calibration_config.json & taxonomy_bundle.json for deploy/hf_static_space/.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plant_disease.calibration import apply_temperature_scaling, compute_joint_probabilities_batch  # noqa: E402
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

CHECKPOINT_PATH = ROOT / "reports" / "unified_extended" / "unified_gated_plant_cnn_extended_best.pt"
REPORTS_DIR = ROOT / "reports" / "unified_extended"
EXPORT_DIR = REPORTS_DIR / "export"

ONNX_FP32_PATH = EXPORT_DIR / "unified_gated_plant_cnn.onnx"
ONNX_INT8_PATH = EXPORT_DIR / "unified_gated_plant_cnn_int8.onnx"
ONNX_WEB_PATH = EXPORT_DIR / "unified_gated_plant_cnn_web.onnx"

CROP_IDX_LIST = [CLASS_TO_CROP_IDX[i] for i in range(len(CLASSES_38))]


def load_pytorch_model(ckpt_path: Path = CHECKPOINT_PATH) -> torch.nn.Module:
    model = build_unified_plant_cnn(num_crops=len(CROPS_14), num_diseases=len(CLASSES_38))
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


class ExportWrapper(torch.nn.Module):
    """Wrapper to guarantee strict tuple outputs for ONNX graph tracer."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        d_logits, c_logits, mask = self.model(x, return_mask=True)
        return d_logits, c_logits, mask


def _ensure_single_file_onnx(onnx_path: Path) -> onnx.ModelProto:
    """Ensure ONNX model embeds all weights inline with no external .data sidecar."""
    data_sidecar = Path(f"{onnx_path}.data")
    model_proto = onnx.load(str(onnx_path), load_external_data=True)
    if data_sidecar.exists():
        onnx.save_model(model_proto, str(onnx_path), save_as_external_data=False)
        data_sidecar.unlink()
    else:
        onnx.save_model(model_proto, str(onnx_path), save_as_external_data=False)
        if data_sidecar.exists():
            data_sidecar.unlink()
    onnx.checker.check_model(str(onnx_path))
    return onnx.load(str(onnx_path), load_external_data=False)


def export_onnx_fp32(model: torch.nn.Module, dummy_input: torch.Tensor) -> None:
    print(f"\n[1/5] Exporting PyTorch model to ONNX FP32 at {ONNX_FP32_PATH}...")
    wrapper = ExportWrapper(model)
    wrapper.eval()

    torch.onnx.export(
        wrapper,
        dummy_input,
        str(ONNX_FP32_PATH),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["disease_logits", "crop_logits", "saliency_mask"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "disease_logits": {0: "batch_size"},
            "crop_logits": {0: "batch_size"},
            "saliency_mask": {0: "batch_size"},
        },
        dynamo=False,
    )
    _ensure_single_file_onnx(ONNX_FP32_PATH)
    assert not Path(f"{ONNX_FP32_PATH}.data").exists(), "Unexpected external .onnx.data sidecar found!"
    print("  ✅ ONNX FP32 single-file graph validated (opset 18, no external .data)!")


def quantize_onnx_models() -> dict[str, Any]:
    print("\n[2/5] Quantizing ONNX models (Full INT8 & Web-Hybrid MatMul/Gemm INT8)...")
    # 1. Full dynamic INT8 (Linear + Conv)
    quantize_dynamic(
        model_input=str(ONNX_FP32_PATH),
        model_output=str(ONNX_INT8_PATH),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
    )
    int8_proto = _ensure_single_file_onnx(ONNX_INT8_PATH)

    # 2. Web-compatible hybrid INT8 (MatMul & Gemm only, Conv stays FP32)
    quantize_dynamic(
        model_input=str(ONNX_FP32_PATH),
        model_output=str(ONNX_WEB_PATH),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
    )
    web_proto = _ensure_single_file_onnx(ONNX_WEB_PATH)

    int8_ops = sorted({n.op_type for n in int8_proto.graph.node})
    web_ops = sorted({n.op_type for n in web_proto.graph.node})
    forbidden_web_ops = {"ConvInteger", "QLinearConv"} & set(web_ops)
    assert not forbidden_web_ops, f"Web-hybrid ONNX must not contain {forbidden_web_ops}"

    print(f"  ✅ Full INT8 exported -> {ONNX_INT8_PATH.name} (ConvInteger present: {'ConvInteger' in int8_ops})")
    print(f"  ✅ Web-Hybrid INT8 exported -> {ONNX_WEB_PATH.name} (ConvInteger/QLinearConv absent: True)")
    return {
        "int8_op_types": int8_ops,
        "web_op_types": web_ops,
        "web_conv_integer_absent": True,
    }


def _make_ort_session(path: Path, num_threads: int | None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    if num_threads is not None:
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _load_image_batch(df: pd.DataFrame, img_root: Path, is_plantdoc: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tensors = []
    y_d, y_c = [], []
    for _, row in df.iterrows():
        img_p = img_root / str(row["relative_path"])
        with Image.open(img_p) as raw:
            img_rgb = preprocess_pil_image(raw, target_size=224, center_crop=True)
        t = TF.normalize(TF.to_tensor(img_rgb), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        tensors.append(t.numpy())
        pv_label = PLANTDOC_TO_PV_MAP[str(row["label"])] if is_plantdoc else str(row["label"])
        d_idx = CLASS_TO_IDX[pv_label]
        y_d.append(d_idx)
        y_c.append(CLASS_TO_CROP_IDX[d_idx])
    return np.stack(tensors, axis=0).astype(np.float32), np.array(y_d, dtype=np.int64), np.array(y_c, dtype=np.int64)


def _cosine_sim_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.where(den > 0.0, den, 1.0)


def _run_onnx_batched(sess: ort.InferenceSession, x_np: np.ndarray, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d_list, c_list, m_list = [], [], []
    for start in range(0, len(x_np), batch_size):
        d, c, m = sess.run(None, {"input": x_np[start : start + batch_size]})
        d_list.append(d)
        c_list.append(c)
        m_list.append(m)
    return np.concatenate(d_list, axis=0), np.concatenate(c_list, axis=0), np.concatenate(m_list, axis=0)


def _run_pt_batched(pt_model: torch.nn.Module, x_np: np.ndarray, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d_list, c_list, m_list = [], [], []
    with torch.no_grad():
        for start in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[start : start + batch_size])
            d, c, m = pt_model(xb, return_mask=True)
            d_list.append(d.numpy())
            c_list.append(c.numpy())
            m_list.append(m.numpy())
    return np.concatenate(d_list, axis=0), np.concatenate(c_list, axis=0), np.concatenate(m_list, axis=0)


def _score_runtime_predictions(
    d_logits: np.ndarray,
    c_logits: np.ndarray,
    y_d: np.ndarray,
    y_c: np.ndarray,
    temp_d: float,
    temp_c: float,
    ref_d_logits: np.ndarray,
    ref_c_logits: np.ndarray,
    ref_joint_pred: np.ndarray,
    ref_marg_pred: np.ndarray,
) -> dict[str, Any]:
    d_probs = apply_temperature_scaling(d_logits, temp_d)
    c_probs = apply_temperature_scaling(c_logits, temp_c)
    joint_probs = compute_joint_probabilities_batch(d_probs, c_probs, CROP_IDX_LIST)

    pred_marg = np.argmax(d_probs, axis=1)
    pred_joint = np.argmax(joint_probs, axis=1)
    pred_crop = np.argmax(c_probs, axis=1)

    present = sorted(set(y_d.tolist()))
    return {
        "n_samples": int(len(y_d)),
        "marginal_top1_acc": float(np.mean(pred_marg == y_d)),
        "joint_top1_acc": float(np.mean(pred_joint == y_d)),
        "joint_macro_f1": float(f1_score(y_d, pred_joint, labels=present, average="macro", zero_division=0)),
        "crop_top1_acc": float(np.mean(pred_crop == y_c)),
        "max_abs_diff_disease_logits": float(np.max(np.abs(d_logits - ref_d_logits))),
        "mean_abs_diff_disease_logits": float(np.mean(np.abs(d_logits - ref_d_logits))),
        "max_abs_diff_crop_logits": float(np.max(np.abs(c_logits - ref_c_logits))),
        "min_cosine_sim_disease_logits": float(np.min(_cosine_sim_rows(d_logits, ref_d_logits))),
        "mean_cosine_sim_disease_logits": float(np.mean(_cosine_sim_rows(d_logits, ref_d_logits))),
        "top1_agreement_joint_vs_fp32": float(np.mean(pred_joint == ref_joint_pred)),
        "top1_agreement_marginal_vs_fp32": float(np.mean(pred_marg == ref_marg_pred)),
    }


def verify_parity_on_datasets(pt_model: torch.nn.Module, temp_d: float, temp_c: float) -> dict[str, Any]:
    print("\n[3/5] Verifying Numerical & Accuracy Parity on PlantDoc/test (n=236) and PlantVillage/test samples...")
    sess_fp32 = _make_ort_session(ONNX_FP32_PATH, num_threads=None)
    sess_int8 = _make_ort_session(ONNX_INT8_PATH, num_threads=None)
    sess_web = _make_ort_session(ONNX_WEB_PATH, num_threads=None)

    pd_df = pd.read_csv(ROOT / "data" / "manifests" / "plantdoc_test.csv")
    x_pd, pd_yd, pd_yc = _load_image_batch(pd_df, ROOT / "data" / "raw" / "PlantDoc" / "test", is_plantdoc=True)

    # Stratified PlantVillage/test subset (10 images per class = 380 images) for cross-domain parity
    pv_df = pd.read_csv(ROOT / "data" / "manifests" / "plantvillage_test.csv")
    pv_sub = pv_df.groupby("label", group_keys=False).head(10).reset_index(drop=True)
    x_pv, pv_yd, pv_yc = _load_image_batch(pv_sub, ROOT / "data" / "raw" / "PlantVillage" / "test", is_plantdoc=False)

    parity_report: dict[str, Any] = {}
    for ds_name, x_np, y_d, y_c in [
        ("plantdoc_test", x_pd, pd_yd, pd_yc),
        ("plantvillage_test_stratified_380", x_pv, pv_yd, pv_yc),
    ]:
        pt_d, pt_c, pt_m = _run_pt_batched(pt_model, x_np)
        fp_d, fp_c, fp_m = _run_onnx_batched(sess_fp32, x_np)
        i8_d, i8_c, i8_m = _run_onnx_batched(sess_int8, x_np)
        wb_d, wb_c, wb_m = _run_onnx_batched(sess_web, x_np)

        pt_dp = apply_temperature_scaling(pt_d, temp_d)
        pt_cp = apply_temperature_scaling(pt_c, temp_c)
        pt_jp = compute_joint_probabilities_batch(pt_dp, pt_cp, CROP_IDX_LIST)
        ref_marg = np.argmax(pt_dp, axis=1)
        ref_joint = np.argmax(pt_jp, axis=1)

        ds_res = {
            "pytorch_fp32": _score_runtime_predictions(pt_d, pt_c, y_d, y_c, temp_d, temp_c, pt_d, pt_c, ref_joint, ref_marg),
            "onnx_fp32": _score_runtime_predictions(fp_d, fp_c, y_d, y_c, temp_d, temp_c, pt_d, pt_c, ref_joint, ref_marg),
            "onnx_int8": _score_runtime_predictions(i8_d, i8_c, y_d, y_c, temp_d, temp_c, pt_d, pt_c, ref_joint, ref_marg),
            "onnx_web_hybrid": _score_runtime_predictions(wb_d, wb_c, y_d, y_c, temp_d, temp_c, pt_d, pt_c, ref_joint, ref_marg),
        }
        ds_res["onnx_fp32"]["max_abs_diff_saliency_mask"] = float(np.max(np.abs(fp_m - pt_m)))
        ds_res["onnx_int8"]["max_abs_diff_saliency_mask"] = float(np.max(np.abs(i8_m - pt_m)))
        ds_res["onnx_web_hybrid"]["max_abs_diff_saliency_mask"] = float(np.max(np.abs(wb_m - pt_m)))

        assert ds_res["onnx_fp32"]["max_abs_diff_disease_logits"] < 1e-3, (
            f"ONNX FP32 logit diff too high on {ds_name}: {ds_res['onnx_fp32']['max_abs_diff_disease_logits']}"
        )
        assert ds_res["onnx_fp32"]["min_cosine_sim_disease_logits"] > 0.99999
        assert ds_res["onnx_fp32"]["top1_agreement_joint_vs_fp32"] == 1.0
        parity_report[ds_name] = ds_res

        print(f"  [{ds_name}, n={len(y_d)}]")
        for r_key, r_val in ds_res.items():
            print(
                f"    {r_key:<16} joint_acc={r_val['joint_top1_acc']*100:5.2f}% "
                f"macro_f1={r_val['joint_macro_f1']*100:5.2f}% "
                f"agree={r_val['top1_agreement_joint_vs_fp32']*100:5.2f}% "
                f"cos={r_val['mean_cosine_sim_disease_logits']:.6f} "
                f"max_diff={r_val['max_abs_diff_disease_logits']:.2e}"
            )

    return parity_report


def _bench_fn(fn, warmup: int, iterations: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times = np.empty(iterations, dtype=np.float64)
    for i in range(iterations):
        t0 = time.perf_counter()
        fn()
        times[i] = (time.perf_counter() - t0) * 1000.0
    mean_ms = float(np.mean(times))
    return {
        "mean_latency_ms": mean_ms,
        "median_latency_ms": float(np.median(times)),
        "p95_latency_ms": float(np.percentile(times, 95)),
        "p99_latency_ms": float(np.percentile(times, 99)),
        "throughput_fps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }


def benchmark_latencies(
    pt_model: torch.nn.Module,
    dummy_input: torch.Tensor,
    warmup: int = 25,
    iterations: int = 200,
) -> dict[str, Any]:
    print(f"\n[4/5] Benchmarking CPU Latencies (warmup={warmup}, iters={iterations}, batch=1)...")
    np_input = dummy_input.numpy()
    orig_pt_threads = torch.get_num_threads()

    pt_size_mb = os.path.getsize(CHECKPOINT_PATH) / (1024 * 1024)
    fp32_size_mb = os.path.getsize(ONNX_FP32_PATH) / (1024 * 1024)
    int8_size_mb = os.path.getsize(ONNX_INT8_PATH) / (1024 * 1024)
    web_size_mb = os.path.getsize(ONNX_WEB_PATH) / (1024 * 1024)

    size_info = {
        "pytorch_fp32": {"file_size_mb": float(pt_size_mb), "size_reduction_pct": 0.0},
        "onnx_fp32": {"file_size_mb": float(fp32_size_mb), "size_reduction_pct": float((1.0 - fp32_size_mb / pt_size_mb) * 100.0)},
        "onnx_int8": {"file_size_mb": float(int8_size_mb), "size_reduction_pct": float((1.0 - int8_size_mb / pt_size_mb) * 100.0)},
        "onnx_web_hybrid": {"file_size_mb": float(web_size_mb), "size_reduction_pct": float((1.0 - web_size_mb / pt_size_mb) * 100.0)},
    }

    thread_modes = [
        ("single_thread_edge", 1),
        ("default_multithread", orig_pt_threads),
    ]
    benchmarks: dict[str, Any] = {}
    csv_rows = []

    try:
        for mode_name, n_threads in thread_modes:
            torch.set_num_threads(n_threads)
            ort_threads = 1 if mode_name == "single_thread_edge" else None

            sess_fp32 = _make_ort_session(ONNX_FP32_PATH, num_threads=ort_threads)
            sess_int8 = _make_ort_session(ONNX_INT8_PATH, num_threads=ort_threads)
            sess_web = _make_ort_session(ONNX_WEB_PATH, num_threads=ort_threads)

            def _run_pt():
                with torch.no_grad():
                    pt_model(dummy_input, return_mask=True)

            def _make_ort_runner(sess_obj: ort.InferenceSession):
                def _run_ort() -> None:
                    sess_obj.run(None, {"input": np_input})

                return _run_ort

            runs = {
                "pytorch_fp32": _bench_fn(_run_pt, warmup=warmup, iterations=iterations),
                "onnx_fp32": _bench_fn(_make_ort_runner(sess_fp32), warmup=warmup, iterations=iterations),
                "onnx_int8": _bench_fn(_make_ort_runner(sess_int8), warmup=warmup, iterations=iterations),
                "onnx_web_hybrid": _bench_fn(_make_ort_runner(sess_web), warmup=warmup, iterations=iterations),
            }
            for r_key, stats in runs.items():
                stats.update(size_info[r_key])
                stats["warmup_runs"] = int(warmup)
                stats["timed_iterations"] = int(iterations)
                stats["threads"] = int(n_threads) if mode_name == "single_thread_edge" else "default"
                csv_rows.append({
                    "Thread Mode": mode_name,
                    "Threads": stats["threads"],
                    "Runtime": r_key,
                    "Model Size (MB)": round(stats["file_size_mb"], 2),
                    "Size Reduction (%)": round(stats["size_reduction_pct"], 2),
                    "Mean Latency (ms)": round(stats["mean_latency_ms"], 3),
                    "Median Latency (ms)": round(stats["median_latency_ms"], 3),
                    "P95 Latency (ms)": round(stats["p95_latency_ms"], 3),
                    "P99 Latency (ms)": round(stats["p99_latency_ms"], 3),
                    "Throughput (FPS)": round(stats["throughput_fps"], 2),
                })
            benchmarks[mode_name] = runs
    finally:
        torch.set_num_threads(orig_pt_threads)

    df = pd.DataFrame(csv_rows)
    df.to_csv(EXPORT_DIR / "edge_latency_benchmark.csv", index=False)
    print("\n" + df.to_string(index=False))

    return {
        "sizes": size_info,
        "latency_benchmarks": benchmarks,
    }


def check_hf_static_space_assets() -> dict[str, Any]:
    print("\n[5/5] Checking calibration_config.json & taxonomy_bundle.json availability...")
    cal_reports = REPORTS_DIR / "calibration_config.json"
    tax_pkg = ROOT / "src" / "plant_disease" / "taxonomy_bundle.json"
    space_dir = ROOT / "deploy" / "hf_static_space"
    space_cal = space_dir / "calibration_config.json"
    space_tax = space_dir / "taxonomy_bundle.json"

    status = {
        "reports_calibration_config_exists": cal_reports.is_file(),
        "reports_calibration_config_path": str(cal_reports.relative_to(ROOT)),
        "src_taxonomy_bundle_exists": tax_pkg.is_file(),
        "src_taxonomy_bundle_path": str(tax_pkg.relative_to(ROOT)),
        "hf_static_space_dir_exists": space_dir.is_dir(),
        "hf_static_space_has_calibration_config": space_cal.is_file(),
        "hf_static_space_has_taxonomy_bundle": space_tax.is_file(),
    }
    if cal_reports.is_file():
        cal = json.loads(cal_reports.read_text(encoding="utf-8"))
        status["calibrated_values"] = {
            "temperature": cal.get("temperature"),
            "crop_temperature": cal.get("crop_temperature"),
            "q_hat": cal.get("q_hat"),
            "energy_threshold": cal.get("energy_threshold"),
        }
    print(f"  calibration_config.json (reports): {status['reports_calibration_config_exists']}")
    print(f"  taxonomy_bundle.json (src):        {status['src_taxonomy_bundle_exists']}")
    print(f"  deploy/hf_static_space/ copies:    cal={status['hf_static_space_has_calibration_config']}, tax={status['hf_static_space_has_taxonomy_bundle']}")
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Unified Gated Plant CNN to ONNX & benchmark runtimes.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument(
        "--refresh-assets",
        action="store_true",
        help="Refresh only hf_static_space_assets in onnx_benchmark_results.json without re-running benchmarks.",
    )
    args = parser.parse_args()

    if args.refresh_assets:
        results_path = REPORTS_DIR / "onnx_benchmark_results.json"
        existing = json.loads(results_path.read_text(encoding="utf-8"))
        existing["hf_static_space_assets"] = check_hf_static_space_assets()
        results_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"\n✅ Refreshed hf_static_space_assets in {results_path.relative_to(ROOT)}")
        return

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    cal_cfg_path = REPORTS_DIR / "calibration_config.json"
    if cal_cfg_path.is_file():
        cal_cfg = json.loads(cal_cfg_path.read_text(encoding="utf-8"))
        temp_d = float(cal_cfg.get("temperature", 1.0))
        temp_c = float(cal_cfg.get("crop_temperature", 1.0))
    else:
        temp_d, temp_c = 1.0, 1.0

    pt_model = load_pytorch_model(args.checkpoint)
    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    export_onnx_fp32(pt_model, dummy_input)
    graph_ops_info = quantize_onnx_models()
    parity_report = verify_parity_on_datasets(pt_model, temp_d, temp_c)
    bench_report = benchmark_latencies(pt_model, dummy_input, warmup=args.warmup, iterations=args.iterations)
    asset_status = check_hf_static_space_assets()

    mt = bench_report["latency_benchmarks"]["default_multithread"]
    st = bench_report["latency_benchmarks"]["single_thread_edge"]
    sizes = bench_report["sizes"]

    edge_summary = {
        "pytorch_size_mb": sizes["pytorch_fp32"]["file_size_mb"],
        "onnx_fp32_size_mb": sizes["onnx_fp32"]["file_size_mb"],
        "onnx_int8_size_mb": sizes["onnx_int8"]["file_size_mb"],
        "onnx_web_size_mb": sizes["onnx_web_hybrid"]["file_size_mb"],
        "onnx_int8_size_reduction_pct": sizes["onnx_int8"]["size_reduction_pct"],
        "onnx_web_size_reduction_pct": sizes["onnx_web_hybrid"]["size_reduction_pct"],
        "multithread_mean_latency_ms": {k: mt[k]["mean_latency_ms"] for k in mt},
        "single_thread_mean_latency_ms": {k: st[k]["mean_latency_ms"] for k in st},
        "pytorch_latency_ms": mt["pytorch_fp32"]["mean_latency_ms"],
        "onnx_fp32_latency_ms": mt["onnx_fp32"]["mean_latency_ms"],
        "onnx_int8_latency_ms": mt["onnx_int8"]["mean_latency_ms"],
        "onnx_web_latency_ms": mt["onnx_web_hybrid"]["mean_latency_ms"],
        "speedup_factor_int8_vs_pytorch": float(mt["pytorch_fp32"]["mean_latency_ms"] / mt["onnx_int8"]["mean_latency_ms"]),
        "speedup_factor_web_vs_pytorch": float(mt["pytorch_fp32"]["mean_latency_ms"] / mt["onnx_web_hybrid"]["mean_latency_ms"]),
    }
    (EXPORT_DIR / "edge_benchmark_summary.json").write_text(json.dumps(edge_summary, indent=2) + "\n", encoding="utf-8")

    full_results = {
        "checkpoint": str(args.checkpoint.relative_to(ROOT)),
        "onnx_exports": {
            "fp32": str(ONNX_FP32_PATH.relative_to(ROOT)),
            "int8": str(ONNX_INT8_PATH.relative_to(ROOT)),
            "web_hybrid": str(ONNX_WEB_PATH.relative_to(ROOT)),
        },
        "graph_verification": graph_ops_info,
        "sizes": sizes,
        "latency_benchmarks": bench_report["latency_benchmarks"],
        "parity_and_accuracy": parity_report,
        "hf_static_space_assets": asset_status,
    }
    (REPORTS_DIR / "onnx_benchmark_results.json").write_text(
        json.dumps(full_results, indent=2) + "\n", encoding="utf-8"
    )
    print("\n✅ Saved onnx_benchmark_results.json, edge_benchmark_summary.json, and edge_latency_benchmark.csv")


if __name__ == "__main__":
    main()
