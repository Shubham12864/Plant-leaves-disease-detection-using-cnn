"""Interactive Diagnostic Engine for Unified Gated Plant CNN.

Provides single-image inference, hierarchical diagnosis, calibrated conformal
prediction set computation, Helmholtz Free Energy OOD checks, and pathogen-accurate
agronomic advisories.
"""
from pathlib import Path
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

try:
    from .calibration import aps_predict, conformal_predict
    from .checkpoint_io import load_checkpoint
    from .models.unified_gated_cnn import build_unified_plant_cnn
    from .taxonomy import (
        CLASSES_38,
        CLASS_TO_CROP_IDX,
        CROPS_14,
        CROP_TO_BOTANICAL_FAMILY,
        IMAGENET_MEAN,
        IMAGENET_STD,
        format_disease_display_name,
        get_disease_profile,
        get_treatment_for_disease,
        preprocess_pil_image,
    )
except ImportError:
    from src.plant_disease.calibration import aps_predict, conformal_predict
    from src.plant_disease.checkpoint_io import load_checkpoint
    from src.plant_disease.models.unified_gated_cnn import build_unified_plant_cnn
    from src.plant_disease.taxonomy import (
        CLASSES_38,
        CLASS_TO_CROP_IDX,
        CROPS_14,
        CROP_TO_BOTANICAL_FAMILY,
        IMAGENET_MEAN,
        IMAGENET_STD,
        format_disease_display_name,
        get_disease_profile,
        get_treatment_for_disease,
        preprocess_pil_image,
    )

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "reports" / "unified_extended" / "unified_gated_plant_cnn_extended_best.pt"
DEFAULT_CALIBRATION_CONFIG = ROOT / "reports" / "unified_extended" / "calibration_config.json"
CROP_IDX_LIST = [CLASS_TO_CROP_IDX[i] for i in range(len(CLASSES_38))]
CONFORMAL_DISPLAY_LIMIT = 8
HIGH_UNCERTAINTY_SET_THRESHOLD = 5


def compute_joint_probabilities(disease_probs: np.ndarray, crop_probs: np.ndarray) -> np.ndarray:
    """Apply hierarchical botanical conditioning: P_joint(d) proportional to P(d|x) * P(crop(d)|x)."""
    joint = disease_probs * crop_probs[CROP_IDX_LIST]
    total = float(joint.sum())
    if total > 0.0:
        return joint / total
    return disease_probs


def _format_candidate_rows(indices: Sequence[int], joint_probs: np.ndarray) -> List[Dict[str, Any]]:
    """Format candidate class indices into display records ordered by caller."""
    return [
        {
            "disease": CLASSES_38[int(idx)],
            "clean_name": format_disease_display_name(CLASSES_38[int(idx)]),
            "crop": CROPS_14[CLASS_TO_CROP_IDX[int(idx)]].replace("_", " "),
            "confidence": float(joint_probs[int(idx)]),
        }
        for idx in indices
    ]


class PlantDiagnosticEngine:
    """Production Diagnostic Engine for Agricultural Field Pathology."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        q_hat: Optional[float] = None,
        energy_threshold: Optional[float] = None,
        temperature: Optional[float] = None,
        crop_temperature: Optional[float] = None,
        conformal_method: Optional[str] = None,
        center_crop: bool = True,
        calibration_config_path: Optional[Union[str, Path]] = None,
    ):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT
        self.center_crop = center_crop

        cfg = self._load_calibration_config(calibration_config_path)
        self.temperature = float(temperature if temperature is not None else cfg.get("temperature", 1.0))
        self.crop_temperature = float(
            crop_temperature if crop_temperature is not None else cfg.get("crop_temperature", 1.0)
        )
        self.q_hat = float(q_hat if q_hat is not None else cfg.get("q_hat", 0.9822))
        self.energy_threshold = float(
            energy_threshold if energy_threshold is not None else cfg.get("energy_threshold", -3.5)
        )
        self.conformal_method = str(
            conformal_method if conformal_method is not None else cfg.get("conformal_method", "aps")
        ).lower()

        if self.temperature <= 0.0 or self.crop_temperature <= 0.0:
            raise ValueError(
                f"Temperatures must be positive (got disease={self.temperature}, crop={self.crop_temperature})"
            )
        if self.conformal_method not in {"aps", "thr"}:
            raise ValueError(f"Unsupported conformal_method {self.conformal_method!r}; expected 'aps' or 'thr'")

        self.model = build_unified_plant_cnn(num_crops=len(CROPS_14), num_diseases=len(CLASSES_38))
        ckpt = load_checkpoint(self.checkpoint_path, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.eval()

    def _load_calibration_config(self, explicit_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
        """Load calibrated inference parameters if present on disk."""
        if explicit_path is not None:
            path = Path(explicit_path)
            if not path.is_file():
                raise FileNotFoundError(f"Calibration config not found: {path}")
            return json.loads(path.read_text(encoding="utf-8"))

        for candidate in (self.checkpoint_path.parent / "calibration_config.json", DEFAULT_CALIBRATION_CONFIG):
            if candidate.is_file():
                return json.loads(candidate.read_text(encoding="utf-8"))
        return {}

    def diagnose_image(self, img_pil: Image.Image) -> Dict[str, Any]:
        """Run single-pass unified inference on an image."""
        img_rgb = preprocess_pil_image(img_pil, target_size=224, center_crop=self.center_crop)
        tensor = TF.to_tensor(img_rgb)
        tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0)

        t0 = time.perf_counter()
        with torch.no_grad():
            d_logits, c_logits, mask = self.model(tensor)
            # Energy must be computed on unscaled logits (T=1.0) so OOD thresholds remain invariant.
            energy = self.model.compute_energy(d_logits).item()
            d_probs = torch.softmax(d_logits / self.temperature, dim=-1)[0].numpy()
            c_probs = torch.softmax(c_logits / self.crop_temperature, dim=-1)[0].numpy()
        inference_ms = (time.perf_counter() - t0) * 1000.0

        # Upsample 14x14 mask to image size
        mask_high = F.interpolate(mask, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()

        # Hierarchical joint conditioning over temperature-scaled probabilities
        joint_probs = compute_joint_probabilities(d_probs, c_probs)
        sorted_d = np.argsort(joint_probs)[::-1]
        top_d_idx = int(sorted_d[0])
        top_c_idx = int(np.argmax(c_probs))

        if self.conformal_method == "thr":
            thr_ids = conformal_predict(joint_probs[None, :], self.q_hat)[0]
            conformal_indices = sorted(thr_ids, key=lambda idx: float(joint_probs[idx]), reverse=True)
        else:
            conformal_indices = aps_predict(joint_probs[None, :], self.q_hat)[0]

        conformal_set = _format_candidate_rows(conformal_indices[:CONFORMAL_DISPLAY_LIMIT], joint_probs)
        conformal_all_classes = [CLASSES_38[int(idx)] for idx in conformal_indices]
        conformal_set_size = int(len(conformal_indices))
        conformal_truncated = bool(conformal_set_size > CONFORMAL_DISPLAY_LIMIT)

        top3 = _format_candidate_rows(sorted_d[:3], joint_probs)
        top5 = _format_candidate_rows(sorted_d[:5], joint_probs)

        pred_disease = CLASSES_38[top_d_idx]
        pred_crop_code = CROPS_14[top_c_idx]
        is_in_distribution = bool(energy < self.energy_threshold)
        high_uncertainty_abstain = bool((not is_in_distribution) or (conformal_set_size > HIGH_UNCERTAINTY_SET_THRESHOLD))
        disease_profile = get_disease_profile(pred_disease)

        return {
            "preprocessed_image": img_rgb,
            "predicted_disease": pred_disease,
            "disease_clean_name": format_disease_display_name(pred_disease),
            "disease_confidence": float(joint_probs[top_d_idx]),
            "marginal_disease_confidence": float(d_probs[top_d_idx]),
            "predicted_crop": pred_crop_code.replace("_", " "),
            "crop_botanical_family": CROP_TO_BOTANICAL_FAMILY.get(pred_crop_code, "Unknown"),
            "crop_confidence": float(c_probs[top_c_idx]),
            "conformal_prediction_set": conformal_set,
            "conformal_all_classes": conformal_all_classes,
            "conformal_set_size": conformal_set_size,
            "conformal_truncated": conformal_truncated,
            "conformal_method": self.conformal_method,
            "high_uncertainty_abstain": high_uncertainty_abstain,
            "top3_candidates": top3,
            "top5_candidates": top5,
            "free_energy": float(energy),
            "energy_threshold": float(self.energy_threshold),
            "temperature": float(self.temperature),
            "crop_temperature": float(self.crop_temperature),
            "q_hat": float(self.q_hat),
            "is_foliar_leaf": is_in_distribution,
            "saliency_mean": float(mask_high.mean()),
            "saliency_mask": mask_high,
            "inference_ms": float(inference_ms),
            "disease_profile": disease_profile,
            "treatment_advisory": get_treatment_for_disease(pred_disease),
        }
