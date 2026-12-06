#!/usr/bin/env python3
"""Interactive Web Application for Unified Gated Plant CNN.

Deployable locally or on Hugging Face Spaces:
- Unified inference via PlantDiagnosticEngine (zero logic duplication)
- Aspect-ratio preserving leaf preprocessing
- Autonomous Spatial Saliency Gating Overlay
- Hierarchical Botanical Crop & Pathology Diagnosis
- Calibrated Split Conformal Risk Control (loaded from calibration_config.json)
- Helmholtz Free Energy Out-of-Distribution (OOD) Scoring
- Pathogen-Accurate Agronomic Treatment Advisory (fungal, bacterial, viral, mite)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Union

from PIL import Image

FILE_DIR = Path(__file__).resolve().parent
REPO_ROOT = FILE_DIR.parents[1] if FILE_DIR.name == "hf_space" else FILE_DIR

for path_candidate in (FILE_DIR, FILE_DIR / "src", REPO_ROOT, REPO_ROOT / "src"):
    str_p = str(path_candidate)
    if str_p not in sys.path:
        sys.path.insert(0, str_p)

try:
    from plant_disease.web_app import (
        build_gradio_demo,
        diagnose_leaf_with_engine,
        discover_repo_root,
        launch_gradio_app,
        load_engine as _shared_load_engine,
        resolve_checkpoint as _shared_resolve_checkpoint,
        resolve_example_files,
    )
except ImportError:
    from src.plant_disease.web_app import (
        build_gradio_demo,
        diagnose_leaf_with_engine,
        discover_repo_root,
        launch_gradio_app,
        load_engine as _shared_load_engine,
        resolve_checkpoint as _shared_resolve_checkpoint,
        resolve_example_files,
    )

REPO_ROOT = discover_repo_root(__file__)


def resolve_checkpoint() -> Path:
    """Resolve local checkpoint or download from Hugging Face Hub if absent."""
    return _shared_resolve_checkpoint(FILE_DIR, REPO_ROOT)


def load_engine(
    checkpoint_path: Optional[Union[str, Path]] = None,
    calibration_config_path: Optional[Union[str, Path]] = None,
):
    """Instantiate the diagnostic engine using root configuration priority."""
    return _shared_load_engine(
        FILE_DIR,
        REPO_ROOT,
        checkpoint_path=checkpoint_path,
        calibration_config_path=calibration_config_path,
        include_reports=False,
    )


ENGINE = load_engine()


def diagnose_leaf(img_input: Optional[Image.Image]):
    return diagnose_leaf_with_engine(ENGINE, img_input)


demo, custom_theme = build_gradio_demo(diagnose_leaf, resolve_example_files(FILE_DIR, REPO_ROOT))


def main() -> None:
    launch_gradio_app(demo, custom_theme)


if __name__ == "__main__":
    main()
