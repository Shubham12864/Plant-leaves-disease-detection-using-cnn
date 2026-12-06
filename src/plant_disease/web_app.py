"""Shared Gradio web UI and calibration helpers for local and HF Space apps."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable, Optional, Union

import gradio as gr
import numpy as np
from PIL import Image

try:
    from .diagnostic_engine import PlantDiagnosticEngine
except ImportError:
    from src.plant_disease.diagnostic_engine import PlantDiagnosticEngine

DEFAULT_CALIBRATION_PARAMS: dict[str, Any] = {
    "temperature": 1.0,
    "crop_temperature": 1.0,
    "q_hat": 0.9822,
    "energy_threshold": -3.5,
    "conformal_method": "aps",
}
CHECKPOINT_FILENAME = "unified_gated_plant_cnn_extended_best.pt"


def discover_repo_root(current_file: Union[str, Path]) -> Path:
    """Resolve repository root from an entrypoint without assuming parent layout."""
    resolved_file = Path(current_file).resolve()
    file_dir = resolved_file.parent
    if file_dir.name == "hf_space" and len(file_dir.parents) >= 2:
        candidate = file_dir.parents[1]
        if (candidate / "src" / "plant_disease").is_dir() or (candidate / "app.py").is_file():
            return candidate
    for candidate in (file_dir, *file_dir.parents):
        if (candidate / "src" / "plant_disease").is_dir():
            return candidate
    return file_dir


def resolve_checkpoint(file_dir: Path, repo_root: Path) -> Path:
    """Resolve local checkpoint or download from Hugging Face Hub if absent."""
    candidates = [
        repo_root / "reports" / "unified_extended" / CHECKPOINT_FILENAME,
        file_dir / "reports" / "unified_extended" / CHECKPOINT_FILENAME,
        file_dir / CHECKPOINT_FILENAME,
        Path("reports/unified_extended") / CHECKPOINT_FILENAME,
    ]
    for p in candidates:
        if p.exists():
            return p
    from huggingface_hub import hf_hub_download

    repo_id = os.environ.get("HF_MODEL_REPO", "Shubham12864/plant-leaf-disease-detection-using-cnn")
    print(f"Downloading weights from Hugging Face Model Hub ({repo_id})...")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=CHECKPOINT_FILENAME,
    )
    return Path(downloaded)


def resolve_calibration_config_path(
    file_dir: Path,
    repo_root: Path,
    *,
    include_reports: bool = False,
) -> Optional[Path]:
    """Resolve calibration_config.json using Space/entry -> repo root -> optional reports priority."""
    candidates = [
        file_dir / "calibration_config.json",
        repo_root / "calibration_config.json",
    ]
    if include_reports:
        candidates.append(repo_root / "reports" / "unified_extended" / "calibration_config.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_calibration_config(
    config_path: Optional[Union[str, Path]] = None,
    *,
    default_resolver: Optional[Callable[[], Optional[Path]]] = None,
) -> dict[str, Any]:
    """Load calibration parameters JSON from an explicit or discovered path."""
    path = Path(config_path) if config_path is not None else (default_resolver() if default_resolver else None)
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _validated_calibration_fields(data: dict[str, Any]) -> dict[str, Any]:
    """Validate calibration fields, resetting any omitted fields to engine defaults."""
    temp = float(data.get("temperature", DEFAULT_CALIBRATION_PARAMS["temperature"]))
    if temp <= 0.0:
        raise ValueError(f"temperature must be positive, got {temp}")
    crop_temp = float(data.get("crop_temperature", DEFAULT_CALIBRATION_PARAMS["crop_temperature"]))
    if crop_temp <= 0.0:
        raise ValueError(f"crop_temperature must be positive, got {crop_temp}")
    q_hat = float(data.get("q_hat", DEFAULT_CALIBRATION_PARAMS["q_hat"]))
    energy_threshold = float(data.get("energy_threshold", DEFAULT_CALIBRATION_PARAMS["energy_threshold"]))
    conformal_method = str(
        data.get("conformal_method", DEFAULT_CALIBRATION_PARAMS["conformal_method"])
    ).lower()
    if conformal_method not in {"aps", "thr"}:
        raise ValueError(f"Unsupported conformal_method {conformal_method!r}; expected 'aps' or 'thr'")
    return {
        "temperature": temp,
        "crop_temperature": crop_temp,
        "q_hat": q_hat,
        "energy_threshold": energy_threshold,
        "conformal_method": conformal_method,
    }


def apply_calibration_config(
    engine: Any,
    config_path: Optional[Union[str, Path]] = None,
    *,
    default_resolver: Optional[Callable[[], Optional[Path]]] = None,
) -> None:
    """Apply calibrated inference fields onto engine, resetting omitted fields to defaults."""
    path = Path(config_path) if config_path is not None else (default_resolver() if default_resolver else None)
    if path is None or not path.is_file():
        return
    data = load_calibration_config(config_path=path)
    validated = _validated_calibration_fields(data)
    for field, value in validated.items():
        setattr(engine, field, value)


def load_engine(
    file_dir: Path,
    repo_root: Path,
    checkpoint_path: Optional[Union[str, Path]] = None,
    calibration_config_path: Optional[Union[str, Path]] = None,
    *,
    include_reports: bool = False,
) -> PlantDiagnosticEngine:
    """Instantiate a diagnostic engine with consistent checkpoint and calibration lookup."""
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else resolve_checkpoint(file_dir, repo_root)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
    if calibration_config_path is None:
        calibration_config_path = resolve_calibration_config_path(
            file_dir,
            repo_root,
            include_reports=include_reports,
        )
    print(f"Loading Unified Gated ConvNeXt-V2 Engine from {ckpt_path}...")
    return PlantDiagnosticEngine(
        checkpoint_path=ckpt_path,
        calibration_config_path=calibration_config_path,
    )


def diagnose_leaf_with_engine(engine: PlantDiagnosticEngine, img_input: Optional[Image.Image]):
    """Run unified diagnosis and format Gradio outputs for a given engine instance."""
    if img_input is None:
        return None, None, "### 📸 Please upload or photograph a leaf to begin diagnosis.", "", ""

    result = engine.diagnose_image(img_input)
    overlay_alpha = 0.45
    img_arr = np.array(result["preprocessed_image"], dtype=np.float32) / 255.0
    mask_high = result["saliency_mask"]

    saliency_colored = np.zeros_like(img_arr)
    saliency_colored[:, :, 0] = np.clip(mask_high * 1.2, 0.0, 1.0)
    saliency_colored[:, :, 1] = np.clip(mask_high * 0.9, 0.0, 1.0)
    saliency_colored[:, :, 2] = np.clip(mask_high * 0.1, 0.0, 1.0)

    blended = np.clip((1.0 - overlay_alpha) * img_arr + overlay_alpha * saliency_colored, 0.0, 1.0)
    result_overlay = Image.fromarray((blended * 255.0).astype(np.uint8))

    foliar_status = "✅ Valid Plant Foliage" if result["is_foliar_leaf"] else "🛑 Non-Foliar / OOD Alert"
    bg_suppression = (1.0 - result["saliency_mean"]) * 100.0
    abstain_banner = ""
    if not result["is_foliar_leaf"]:
        abstain_banner = (
            f"\n- **⚠️ Abstention Guard:** **OOD Rejection** "
            f"*(E(x) = {result['free_energy']:.2f} ≥ τ_E = {result['energy_threshold']:.2f})*"
        )
    elif result.get("high_uncertainty_abstain"):
        abstain_banner = (
            f"\n- **⚠️ Abstention Guard:** **High Uncertainty** "
            f"*(Conformal set spans {result['conformal_set_size']} classes > 5; verify before treatment)*"
        )

    diagnosis_md = f"""### 🌿 Primary Diagnosis
- **Crop Species & Botanical Family:** **{result['predicted_crop']}** (*{result['crop_botanical_family']}*, {result['crop_confidence']*100:.1f}% confidence)
- **Diagnosed Pathology:** **{result['disease_clean_name']}** ({result['disease_confidence']*100:.1f}% confidence)
- **Foliar & Energy Check:** {foliar_status} *(E(x) = {result['free_energy']:.2f} vs τ_E = {result['energy_threshold']:.2f} | Suppressed ~{bg_suppression:.0f}% background clutter | {result['inference_ms']:.1f} ms)*{abstain_banner}
"""

    conf_items = result["conformal_prediction_set"]
    conf_lines = [
        f"• **{item['crop']}**: {item['clean_name']} ({item['confidence']*100:.1f}%)"
        for item in conf_items
    ]
    if result.get("conformal_truncated"):
        extra = result["conformal_set_size"] - len(conf_items)
        conf_lines.append(f"• *+{extra} more candidate classes in full safe set ({result['conformal_set_size']} total)*")
    conf_set_str = "\n".join(conf_lines)
    conformal_md = (
        f"*Calibrated Split Conformal Safe Set ({result.get('conformal_method', 'aps').upper()}, "
        f"$\\hat{{q}} = {engine.q_hat:.4f}$, true set size = {result['conformal_set_size']} classes, "
        f"showing {len(conf_items)}):*\n\n{conf_set_str}"
    )

    advisory = result.get("disease_profile") or result["treatment_advisory"]
    treatment_md = f"""### 🚜 Treatment Advisory for {result['disease_clean_name']}
- **🔬 Causal Agent:** {advisory.get('pathogen', 'Unverified')} (*{advisory.get('kingdom_group', 'Unknown')}*)
- **🎯 FRAC / IRAC & Target Site:** `{advisory.get('frac_irac_code', 'Consult extension')}` — {advisory.get('target_site', 'Unverified')}
- **🌱 Organic / Biological Control:**  
  {advisory['organic']}
- **💊 Chemical / Vector Treatment:**  
  {advisory['chemical']}
- **✂️ Cultural / Field Prevention:**  
  {advisory['cultural']}
- **⚖️ Regulatory Note:**  
  {advisory.get('regulatory_note', '')}
"""

    top3_dict = {
        item["disease"].replace("___", " → ").replace("_", " "): float(item["confidence"])
        for item in result["top3_candidates"]
    }

    return result_overlay, top3_dict, diagnosis_md, conformal_md, treatment_md


def resolve_example_files(file_dir: Path, repo_root: Path) -> list[list[str]]:
    """Locate example leaf images from the local app directory or repository root."""
    example_dir = file_dir / "examples"
    if not example_dir.exists():
        example_dir = repo_root / "examples"
    return sorted([[str(p)] for p in example_dir.glob("*.jpg")]) if example_dir.exists() else []


def build_gradio_demo(
    diagnose_fn: Callable[[Optional[Image.Image]], tuple[Any, ...]],
    example_files: list[list[str]],
) -> tuple[gr.Blocks, Any]:
    """Construct the Gradio Blocks UI and theme."""
    custom_theme = gr.themes.Soft(
        primary_hue="emerald",
        secondary_hue="teal",
        neutral_hue="slate",
    )

    with gr.Blocks(title="🌿 Plant Leaf Disease Detection") as demo:
        gr.Markdown("""# 🌿 Plant Leaf Disease Detection & Treatment Guide
Upload or take a photo of a plant leaf across **14 crop species** (**8 botanical families**, **38 pathology classes**) to get an instant diagnosis, spatial saliency heatmap, calibrated conformal safe set, Helmholtz OOD check, and pathogen-specific treatment recommendations.
""")

        with gr.Row():
            with gr.Column(scale=5):
                input_img = gr.Image(type="pil", label="Upload Leaf Photo or Camera Snapshot", sources=["upload", "webcam"])
                diagnose_btn = gr.Button("🔍 Diagnose Leaf", variant="primary", size="lg")

                if example_files:
                    gr.Markdown("#### 🧪 Test With Sample Leaves:")
                    gr.Examples(
                        examples=example_files,
                        inputs=[input_img],
                        outputs=[],
                        fn=diagnose_fn,
                        cache_examples=False,
                    )

            with gr.Column(scale=5):
                diag_box = gr.Markdown("### 🌿 Diagnosis Results\n*Upload a photo or click a sample to see results.*")
                label_output = gr.Label(num_top_classes=3, label="Top Diagnoses & Confidence")
                output_img = gr.Image(type="pil", label="Lesion Focus Saliency Heatmap")
                treat_box = gr.Markdown("### 🚜 Treatment Advisory\n*Recommended agronomic protocols will appear here.*")

                with gr.Accordion("🛡️ Statistical Safety Set (Split Conformal Guarantee)", open=False):
                    conf_box = gr.Markdown("*Statistical guarantees will appear here upon diagnosis.*")

        diagnose_btn.click(
            fn=diagnose_fn,
            inputs=[input_img],
            outputs=[output_img, label_output, diag_box, conf_box, treat_box],
        )
        input_img.change(
            fn=diagnose_fn,
            inputs=[input_img],
            outputs=[output_img, label_output, diag_box, conf_box, treat_box],
        )

    return demo, custom_theme


def launch_gradio_app(demo: gr.Blocks, custom_theme: Any) -> None:
    """Parse CLI arguments and launch the Gradio interface."""
    parser = argparse.ArgumentParser(description="Run Plant Leaf Disease Gradio Interface")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host IP")  # noqa: S104
    parser.add_argument("--port", type=int, default=7860, help="Port number")
    parser.add_argument("--share", action="store_true", help="Generate public gradio.live tunnel URL")
    args = parser.parse_args()

    print("\n=======================================================")
    print("🌿 LAUNCHING PLANT CNN GRADIO WEB INTERFACE")
    print("=======================================================")
    print(f"Local URL:   http://localhost:{args.port}")
    if args.share:
        print("Share Mode:  Enabled (generating public https://*.gradio.live URL)")
    print("=======================================================\n")

    demo.launch(server_name=args.host, server_port=args.port, share=args.share, theme=custom_theme)
