#!/usr/bin/env python3
"""Automated Publishing Script for Hugging Face Models and Spaces.

Usage:
    export HF_TOKEN="hf_your_token_here"
    python scripts/push_to_huggingface.py --username Shubham12864
    python scripts/push_to_huggingface.py --dry-run
"""
import argparse
import os
from pathlib import Path
from typing import List, Tuple
from huggingface_hub import HfApi, create_repo

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports" / "unified_extended"
EXPORT_DIR = REPORTS_DIR / "export"
DEPLOY_DIR = ROOT / "deploy"


def collect_publish_manifest() -> Tuple[List[Tuple[Path, str]], Path, List[Path]]:
    """Collect and validate all model hub and static space artifacts before upload."""
    model_stage = DEPLOY_DIR / "hf_model"
    space_dir = DEPLOY_DIR / "hf_static_space"

    onnx_fp32 = EXPORT_DIR / "unified_gated_plant_cnn.onnx"
    onnx_int8 = EXPORT_DIR / "unified_gated_plant_cnn_int8.onnx"
    onnx_web = EXPORT_DIR / "unified_gated_plant_cnn_web.onnx"
    pt_best = REPORTS_DIR / "unified_gated_plant_cnn_extended_best.pt"
    calib_config = REPORTS_DIR / "calibration_config.json"
    taxonomy_bundle = ROOT / "src" / "plant_disease" / "taxonomy_bundle.json"

    model_files = [
        (model_stage / "README.md", "README.md"),
        (onnx_int8, "unified_gated_plant_cnn_int8.onnx"),
        (onnx_web, "unified_gated_plant_cnn_web.onnx"),
        (onnx_fp32, "unified_gated_plant_cnn.onnx"),
        (pt_best, "unified_gated_plant_cnn_extended_best.pt"),
        (calib_config, "calibration_config.json"),
        (taxonomy_bundle, "taxonomy_bundle.json"),
        (EXPORT_DIR / "edge_latency_benchmark.csv", "edge_latency_benchmark.csv"),
        (EXPORT_DIR / "edge_benchmark_summary.json", "edge_benchmark_summary.json"),
        (REPORTS_DIR / "onnx_benchmark_results.json", "onnx_benchmark_results.json"),
        (REPORTS_DIR / "conformal_calibration_results.json", "conformal_calibration_results.json"),
        (REPORTS_DIR / "ood_benchmark_results.json", "ood_benchmark_results.json"),
        (REPORTS_DIR / "statistical_benchmark_summary.json", "statistical_benchmark_summary.json"),
    ]

    required_space_files = [
        space_dir / "README.md",
        space_dir / "index.html",
        space_dir / "manifest.json",
        space_dir / "sw.js",
        space_dir / "calibration_config.json",
        space_dir / "taxonomy_bundle.json",
        space_dir / "icons" / "icon-192.png",
        space_dir / "icons" / "icon-512.png",
        space_dir / "samples" / "tomato_early_blight.jpg",
        space_dir / "samples" / "corn_common_rust.jpg",
        space_dir / "samples" / "apple_scab.jpg",
        space_dir / "samples" / "potato_late_blight.jpg",
        space_dir / "samples" / "apple_healthy.jpg",
    ]

    missing = [str(src) for src, _ in model_files if not src.is_file()]
    missing.extend(str(p) for p in required_space_files if not p.is_file())
    if missing:
        raise FileNotFoundError(
            "Missing required release assets for Hugging Face upload:\n  - " + "\n  - ".join(missing)
        )

    return model_files, space_dir, required_space_files


def publish_to_huggingface(username: str, token: str, dry_run: bool = False):
    model_repo_id = f"{username}/plant-leaf-disease-detection-using-cnn"
    space_repo_id = f"{username}/plant-leaf-disease-detection-using-cnn"

    files_to_upload, space_dir, required_space_files = collect_publish_manifest()
    onnx_web = EXPORT_DIR / "unified_gated_plant_cnn_web.onnx"

    print("\n=======================================================")
    print("🚀 PUBLISHING RESEARCH ASSETS TO HUGGING FACE" + (" [DRY RUN]" if dry_run else ""))
    print("=======================================================")
    print(f"Target Username:    {username}")
    print(f"Model Repository:   https://huggingface.co/{model_repo_id}")
    print(f"Interactive Space:  https://huggingface.co/spaces/{space_repo_id}")

    if dry_run:
        print("\n[Dry Run] Validated Model Hub upload files:")
        for src, dst_name in files_to_upload:
            print(f"  OK {src.relative_to(ROOT)} -> {dst_name} ({src.stat().st_size:,} bytes)")
        print(f"\n[Dry Run] Validated Static Space folder ({space_dir.relative_to(ROOT)}):")
        for p in required_space_files:
            print(f"  OK {p.relative_to(space_dir)} ({p.stat().st_size:,} bytes)")
        print(f"  OK {onnx_web.relative_to(ROOT)} -> unified_gated_plant_cnn_web.onnx ({onnx_web.stat().st_size:,} bytes)")
        print("\n[Dry Run] All assets verified; no remote upload performed.")
        return

    api = HfApi(token=token)

    # 1. Create & Upload Model Repository
    print(f"\n[1/2] Syncing Model Repository ({model_repo_id})...")
    create_repo(repo_id=model_repo_id, repo_type="model", token=token, exist_ok=True)
    (DEPLOY_DIR / "hf_model").mkdir(parents=True, exist_ok=True)

    for src, dst_name in files_to_upload:
        print(f"  Uploading {src.name} -> {dst_name}...")
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst_name,
            repo_id=model_repo_id,
            repo_type="model",
            commit_message=f"Upload {dst_name} [scientific release]",
        )

    print("  ✅ Model repository published successfully!")

    # 2. Create & Upload Space Repository (Clean In-Browser WebAssembly Edge App)
    print(f"\n[2/2] Syncing Interactive Space ({space_repo_id})...")
    create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk="static",
        token=token,
        exist_ok=True,
    )

    # Clean old python or obsolete files/folders if present
    obsolete_files = [
        "app.py",
        "requirements.txt",
        "unified_gated_plant_cnn_int8.onnx",
        "style.css",
        "samples/corn_rust.jpg",
    ]
    for obs in obsolete_files:
        try:
            api.delete_file(
                path_in_repo=obs,
                repo_id=space_repo_id,
                repo_type="space",
                commit_message=f"Clean {obs}",
            )
        except Exception:
            pass

    for obs_dir in ("src", "examples"):
        try:
            api.delete_folder(
                path_in_repo=obs_dir,
                repo_id=space_repo_id,
                repo_type="space",
                commit_message=f"Clean {obs_dir} folder",
            )
        except Exception:
            pass

    print(f"  Uploading clean Web App from {space_dir}...")
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=space_repo_id,
        repo_type="space",
        commit_message="Deploy offline-ready PWA + WebGPU/WASM plant leaf disease diagnostic app",
        ignore_patterns=["*__pycache__*", "*.pyc", ".pytest_cache*"],
    )

    print("  Uploading unified_gated_plant_cnn_web.onnx to Space fallback...")
    api.upload_file(
        path_or_fileobj=str(onnx_web),
        path_in_repo="unified_gated_plant_cnn_web.onnx",
        repo_id=space_repo_id,
        repo_type="space",
        commit_message="Sync Space-local fallback ONNX web graph",
    )

    print("\n=======================================================")
    print("🎉 DEPLOYMENT COMPLETE!")
    print(f"👉 Public Model: https://huggingface.co/{model_repo_id}")
    print(f"👉 Live Web App: https://huggingface.co/spaces/{space_repo_id}")
    print("=======================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Publish Plant CNN to Hugging Face")
    parser.add_argument("--username", type=str, default=None, help="Hugging Face username")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face User Access Token (write permissions)")
    parser.add_argument("--dry-run", action="store_true", help="Validate all local upload assets without pushing")
    args = parser.parse_args()

    if args.dry_run:
        publish_to_huggingface(args.username or "Shubham12864", token="", dry_run=True)
        return

    token = args.token or os.environ.get("HF_TOKEN")
    if not token:
        print("\n[Notice] No Hugging Face token provided.")
        print("To push to Hugging Face, generate a free token at https://huggingface.co/settings/tokens (Write scope), then run:")
        print('  export HF_TOKEN="hf_your_token_here"')
        print("  python scripts/push_to_huggingface.py\n")
        return

    api = HfApi(token=token)
    try:
        user_info = api.whoami()
        username = args.username or user_info.get("name")
    except Exception as e:
        print(f"Error fetching user info from Hugging Face: {e}")
        username = args.username or "Shubham12864"

    publish_to_huggingface(username, token, dry_run=False)


if __name__ == "__main__":
    main()
