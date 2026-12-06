#!/usr/bin/env python3
"""Hugging Face Gradio Space entrypoint sharing UI and calibration logic cleanly."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional, Union

from PIL import Image

FILE_DIR = Path(__file__).resolve().parent
REPO_ROOT = FILE_DIR.parents[1] if FILE_DIR.name == "hf_space" else FILE_DIR

for path_candidate in (FILE_DIR, FILE_DIR / "src", REPO_ROOT, REPO_ROOT / "src"):
    str_p = str(path_candidate)
    if str_p not in sys.path:
        sys.path.insert(0, str_p)

try:
    from plant_disease.web_app import (
        apply_calibration_config as _shared_apply_calibration_config,
        build_gradio_demo,
        diagnose_leaf_with_engine,
        discover_repo_root,
        launch_gradio_app,
        load_calibration_config as _shared_load_calibration_config,
        load_engine as _shared_load_engine,
        resolve_calibration_config_path as _shared_resolve_calibration_config_path,
        resolve_checkpoint as _shared_resolve_checkpoint,
        resolve_example_files,
    )
except ImportError:
    from src.plant_disease.web_app import (
        apply_calibration_config as _shared_apply_calibration_config,
        build_gradio_demo,
        diagnose_leaf_with_engine,
        discover_repo_root,
        launch_gradio_app,
        load_calibration_config as _shared_load_calibration_config,
        load_engine as _shared_load_engine,
        resolve_calibration_config_path as _shared_resolve_calibration_config_path,
        resolve_checkpoint as _shared_resolve_checkpoint,
        resolve_example_files,
    )

REPO_ROOT = discover_repo_root(__file__)


def resolve_calibration_config_path() -> Optional[Path]:
    """Resolve calibration_config.json using Space -> repo root -> reports priority."""
    return _shared_resolve_calibration_config_path(FILE_DIR, REPO_ROOT, include_reports=True)


def load_calibration_config(config_path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Load calibration parameters JSON from an explicit or discovered path."""
    return _shared_load_calibration_config(
        config_path=config_path,
        default_resolver=resolve_calibration_config_path,
    )


def apply_calibration_config(engine: Any, config_path: Optional[Union[str, Path]] = None) -> None:
    """Apply calibrated inference fields onto engine, resetting omitted fields to defaults."""
    _shared_apply_calibration_config(
        engine,
        config_path=config_path,
        default_resolver=resolve_calibration_config_path,
    )


def resolve_checkpoint() -> Path:
    """Resolve local checkpoint or download from Hugging Face Hub if absent."""
    return _shared_resolve_checkpoint(FILE_DIR, REPO_ROOT)


def load_engine(
    checkpoint_path: Optional[Union[str, Path]] = None,
    calibration_config_path: Optional[Union[str, Path]] = None,
):
    """Instantiate a diagnostic engine using Space calibration lookup consistency."""
    return _shared_load_engine(
        FILE_DIR,
        REPO_ROOT,
        checkpoint_path=checkpoint_path,
        calibration_config_path=calibration_config_path,
        include_reports=True,
    )


ENGINE = load_engine()


def diagnose_leaf(img_input: Optional[Image.Image]):
    return diagnose_leaf_with_engine(ENGINE, img_input)


demo, custom_theme = build_gradio_demo(diagnose_leaf, resolve_example_files(FILE_DIR, REPO_ROOT))


def main() -> None:
    launch_gradio_app(demo, custom_theme)


if __name__ == "__main__":
    main()
