#!/usr/bin/env python3
"""Autonomous Multi-Phase Pipeline Runner for Plant Leaf Disease Detection on Kaggle.

Orchestrates:
- Phase 1: Spatial Isolation & Diagnostic Benchmarking (COMPLETE)
- Phase 2: Photometric & Domain Invariant Fine-Tuning (IN PROGRESS)
- Phase 3: Hierarchical Dual-Head & Energy-Regularized Training
- Phase 4: Two-Stage Integrated Inference & Conformal Safety
- Phase 5: Synthesis of Final Scientific Paper & Technical Report

Features:
- Automated status polling of Kaggle GPU kernels
- Mobile push notifications via ntfy.sh topic
- Automatic artifact pulling and JSON logging
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_USER = "shubhamkumar12864"
NTFY_TOPIC = "shubham-plant-research"  # Topic for Android push notifications
SLUG_RE = re.compile(r"^[a-z0-9-]+$")

PHASES = {
    "phase1": {
        "slug": "phase-1-spatial-isolation-yolo11",
        "title": "Phase 1: Spatial Isolation & Diagnostic Benchmarking",
        "out_dir": ROOT / "reports" / "phase1_spatial",
    },
    "phase2": {
        "slug": "phase-2-photometric-domain-adaptation",
        "title": "Phase 2: Photometric & Domain Invariant Fine-Tuning",
        "out_dir": ROOT / "reports" / "phase2_domain",
    },
    "phase3": {
        "slug": "phase-3-hierarchical-energy-loss",
        "title": "Phase 3: Hierarchical Dual-Head & Energy-Regularized Loss",
        "out_dir": ROOT / "reports" / "phase3_hierarchical",
    },
    "phase4": {
        "slug": "phase-4-twostage-conformal-pipeline",
        "title": "Phase 4: Two-Stage Integrated Pipeline & Conformal Safety",
        "out_dir": ROOT / "reports" / "phase4_pipeline",
    },
}


def _validate_slug(slug: str) -> str:
    if not SLUG_RE.fullmatch(slug):
        raise ValueError(f"Invalid Kaggle kernel slug: {slug!r}")
    return slug


def _resolve_executable(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise FileNotFoundError(f"Required executable {name!r} was not found on PATH.")
    return exe


def build_kaggle_env() -> dict[str, str]:
    """Return an environment with Kaggle credentials verified from env or ~/.kaggle/.

    Never falls back to any embedded literal token.
    """
    env = os.environ.copy()

    if env.get("KAGGLE_API_TOKEN", "").strip():
        return env
    if env.get("KAGGLE_USERNAME", "").strip() and env.get("KAGGLE_KEY", "").strip():
        return env

    kaggle_dir = Path(env.get("KAGGLE_CONFIG_DIR") or (Path.home() / ".kaggle"))
    kaggle_json = kaggle_dir / "kaggle.json"
    access_token_file = kaggle_dir / "access_token"

    if kaggle_json.is_file():
        try:
            creds = json.loads(kaggle_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Failed to read Kaggle credentials from {kaggle_json}: {exc}") from exc
        if isinstance(creds, dict):
            raw_token = creds.get("token")
            token = raw_token.strip() if isinstance(raw_token, str) else ""
            if token:
                env["KAGGLE_API_TOKEN"] = token
                return env
            raw_user = creds.get("username")
            raw_key = creds.get("key")
            username = raw_user.strip() if isinstance(raw_user, str) else ""
            key = raw_key.strip() if isinstance(raw_key, str) else ""
            if username and key:
                return env

    if access_token_file.is_file():
        token_text = access_token_file.read_text(encoding="utf-8").strip()
        if token_text:
            env["KAGGLE_API_TOKEN"] = token_text
            return env

    raise RuntimeError(
        "Kaggle credentials not found. Set KAGGLE_API_TOKEN (or KAGGLE_USERNAME and KAGGLE_KEY) "
        f"in the environment, or place a valid kaggle.json / access_token in {kaggle_dir}."
    )


def notify_mobile(message: str, title: str = "Plant Disease Research"):
    """Send free, instant push notification to Android phone via ntfy.sh."""
    try:
        curl_exe = _resolve_executable("curl")
        cmd = [
            curl_exe,
            "-sS",
            "-f",
            "-H",
            f"Title: {title}",
            "-d",
            message,
            f"https://ntfy.sh/{NTFY_TOPIC}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)  # noqa: S603
        if res.returncode != 0:
            detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
            print(f"Notice: Push notification failed ({detail})", file=sys.stderr)
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"Notice: Push notification skipped ({exc})")


def get_kernel_status(slug: str) -> str:
    safe_slug = _validate_slug(slug)
    env = build_kaggle_env()
    uv_exe = _resolve_executable("uv")
    cmd = [uv_exe, "tool", "run", "--with", "six", "kaggle", "kernels", "status", f"{KAGGLE_USER}/{safe_slug}"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=30, check=False)  # noqa: S603
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError(f"Failed to query Kaggle kernel status for {safe_slug}: {exc}") from exc

    out = res.stdout.strip()
    err = res.stderr.strip()
    if res.returncode != 0:
        detail = " | ".join(part for part in (err, out) if part) or f"exit code {res.returncode}"
        raise RuntimeError(f"Kaggle status command failed for {safe_slug} (exit {res.returncode}): {detail}")
    if "KernelWorkerStatus.COMPLETE" in out:
        return "COMPLETE"
    if "KernelWorkerStatus.RUNNING" in out:
        return "RUNNING"
    if "KernelWorkerStatus.FAILED" in out or "KernelWorkerStatus.ERROR" in out:
        return "FAILED"
    if not out:
        detail = err or "empty output from Kaggle CLI"
        raise RuntimeError(f"Kaggle status command returned no status for {safe_slug}: {detail}")
    return out


def download_kernel_outputs(slug: str, out_dir: Path) -> str:
    safe_slug = _validate_slug(slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_kaggle_env()
    uv_exe = _resolve_executable("uv")
    cmd = [uv_exe, "tool", "run", "--with", "six", "kaggle", "kernels", "output", f"{KAGGLE_USER}/{safe_slug}", "-p", str(out_dir)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120, check=False)  # noqa: S603
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError(f"Failed to download Kaggle kernel outputs for {safe_slug}: {exc}") from exc

    out = (res.stdout or "").strip()
    err = (res.stderr or "").strip()
    if res.returncode != 0:
        detail = " | ".join(part for part in (err, out) if part) or f"exit code {res.returncode}"
        raise RuntimeError(f"Kaggle output download failed for {safe_slug} (exit {res.returncode}): {detail}")
    return out


if __name__ == "__main__":
    current_phase = sys.argv[1] if len(sys.argv) > 1 else "phase2"
    if current_phase not in PHASES:
        print(f"Unknown phase {current_phase!r}. Expected one of: {', '.join(PHASES)}", file=sys.stderr)
        sys.exit(2)
    info = PHASES[current_phase]
    print(f"Monitoring {info['title']} ({info['slug']})...")

    try:
        status = get_kernel_status(info["slug"])
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Current Status: {status}")
