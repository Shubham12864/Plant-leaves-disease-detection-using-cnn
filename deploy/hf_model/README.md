---
license: mit
library_name: onnx
tags:
- image-classification
- agricultural-ai
- plant-leaf-disease
- pure-2d-cnn
- convnext-v2
- conformal-prediction
- onnx
- edge-ai
datasets:
- plantvillage
- plantdoc
metrics:
- accuracy
- f1
model-index:
- name: plant-leaf-disease-detection-using-cnn
  results:
  - task:
      type: image-classification
      name: Agricultural Leaf Pathology Diagnosis
    dataset:
      name: PlantDoc Zero-Leakage Blind Test (n=236, 27 classes)
      type: plantdoc
    metrics:
    - type: accuracy
      value: 68.22
      name: Field Joint Pathology Accuracy (PlantDoc/test)
    - type: f1
      value: 67.95
      name: Field Joint Macro-F1 (PlantDoc/test)
    - type: accuracy
      value: 85.17
      name: Field Crop Species Accuracy (PlantDoc/test)
    - type: consistency
      value: 98.73
      name: Joint Taxonomic Consistency (PlantDoc/test)
  - task:
      type: image-classification
      name: Lab Leaf Pathology Diagnosis
    dataset:
      name: PlantVillage Blind Test (n=10,709, 38 classes)
      type: plantvillage
    metrics:
    - type: accuracy
      value: 99.37
      name: Lab Joint Pathology Accuracy (PlantVillage/test)
    - type: f1
      value: 99.19
      name: Lab Joint Macro-F1 (PlantVillage/test)
    - type: consistency
      value: 99.95
      name: Joint Taxonomic Consistency (PlantVillage/test)
---

# 🌿 Plant Leaf Disease Detection Using CNN

**Official Capstone Project & Benchmark:** `plant-leaf-disease-detection-using-cnn`  
**Author:** Shubham Kumar (`Shubham12864`)  
**Deployment Formats:** PyTorch (`.pt`), ONNX FP32 (`unified_gated_plant_cnn.onnx`), ONNX INT8 (`unified_gated_plant_cnn_int8.onnx`), and ONNX Web-Hybrid INT8 (`unified_gated_plant_cnn_web.onnx`)

---

## 🔬 Architectural Innovations

Eliminates the limitations of discrete multi-tool pipelines (YOLO cropping + classifier glue code) by creating a **single, unified, end-to-end differentiable neural network** covering **14 crop species** across **8 botanical families** and **38 pathology classes** (`28.25M` parameters):

```
Input Image (224x224x3, 256 -> 224 aspect-ratio-preserving center crop)
         │
         ▼
[ConvNeXt-V2 Backbone with GRN]
Stage 0 (96-d) ──► Stage 1 (192-d) ──► Stage 2 (384-d, 14x14)
                                              │
                                              ▼
                         [Differentiable Spatial Saliency Gating]
                         M(x) in [0, 1] via GroupNorm(1, C) + Conv2D
                         Controlled Attenuation: F_gated = F * (0.1 + 0.9 * M)
                         (M_mean = 0.352 PlantDoc/test, 0.355 PlantVillage/test)
                                              │
                                              ▼
                                       Stage 3 (768-d)
                                              │
                                              ▼
                         [Hierarchical Conditioned Dual Head]
                         ├── Head 1: Crop Species (14 crops / 8 botanical families:
                         │           85.17% PlantDoc/test, 99.81% PlantVillage/test Acc)
                         └── Head 2: Conditioned Pathology (38 classes:
                                     68.22% PlantDoc/test, 99.37% PlantVillage/test Acc)
                                              │
                                              ▼
                         [Free Helmholtz Energy Safety Head]
                         E(x) = -logsumexp(logits) on unscaled logits (tau_E = -6.27)
```

1. **Autonomous Spatial Gating Module:**
   Learns to distinguish healthy/diseased leaf foliage from non-foliar background (soil, hands, pots, sky) directly in latent feature space:
   $$F_{\text{gated}} = F \odot \Big(\alpha + (1 - \alpha) \cdot M(x)\Big), \quad \alpha = 0.1$$
   Produces mean mask activations $\bar{M} = 0.3516$ on PlantDoc/test ($\sim 64.8\%$ mean attenuation) and $\bar{M} = 0.3552$ on PlantVillage/test ($\sim 64.5\%$ mean attenuation) without requiring external bounding-box object detectors.
2. **Hierarchical Taxonomic Conditioning:**
   Conditions disease diagnostic logits on temperature-scaled crop probabilities ($T_d = 1.1085$, $T_c = 1.4322$), achieving **$98.73\%$ joint taxonomic consistency** on PlantDoc/test ($n=236$) and **$99.95\%$** on PlantVillage/test ($n=10,709$), while cutting out-of-mapping PV-only predictions on PlantDoc/test from `25.42%` to `0.42%` (`1/236`).
3. **Split Conformal Prediction & Helmholtz OOD Guard:**
   - **Split Conformal APS** ($\alpha = 0.05$, calibrated $\hat{q} = 0.9998$ on `PlantDoc-Calib` $n=342$) achieves **$98.73\%$ empirical coverage** on PlantDoc/test (mean set size `12.60`, `100.0%` singleton selective accuracy) and **$99.99\%$** on PlantVillage/test (mean set size `7.41`), while RAPS narrows sets to `5.84` at `92.80%` coverage. Temperature scaling reduces marginal PlantDoc ECE from `0.5784` (EfficientNet-B0 baseline) to `0.1089` (adaptive ECE `0.0928`).
   - **Helmholtz Free Energy OOD Scoring** ($\tau_E = -6.27$) achieves **0.9860 macro AUROC** vs PlantDoc/test (`4.95%` FPR95) and **0.9947 macro AUROC** vs PlantVillage/test (`1.25%` FPR95) across `38,912` held-out OOD images (CIFAR-10, DTD, SVHN, synthetic noise).

---

## 📊 Edge Benchmarking (PyTorch vs. ONNX FP32 / INT8 / Web-Hybrid)

Measured on CPU across `25` warmup runs and `200` timed iterations (`reports/unified_extended/onnx_benchmark_results.json`), with parity verified over `616` images (`236` PlantDoc/test + `380` stratified PlantVillage/test):

| Runtime Engine | Precision | Model Size | Size Reduction | Multithread Mean | 1-Thread Mean | Multithread FPS | PlantDoc/test Top-1 Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch (Base)** | FP32 | 107.83 MB | 0.0% | 74.90 ms | 237.15 ms | 13.35 FPS | Reference (67.37% live-PIL) |
| **ONNX Runtime** | FP32 | 107.89 MB | -0.05% | 81.68 ms | 213.51 ms | 12.24 FPS | 100.00% |
| **ONNX Runtime (Edge)** | INT8 | 27.69 MB | 74.32% | 320.19 ms | 335.00 ms | 3.12 FPS | 99.15% |
| **ONNX Runtime (Web-Hybrid)** | **INT8 (MatMul)** | **33.97 MB** | **68.50%** | **65.31 ms** | **151.07 ms** | **15.31 FPS** | **99.58%** |

*Numerical Parity Verification: Maximum absolute logit difference between PyTorch FP32 and ONNX FP32 is `1.09e-4` on PlantDoc/test and `3.79e-5` on PlantVillage-380 (`100.0%` top-1 agreement on both). `unified_gated_plant_cnn_web.onnx` removes `ConvInteger` operators (`web_conv_integer_absent = true`) for fast WebGPU/WASM browser execution (`100.0%` top-1 parity on PlantVillage-380).*

---

## 💻 Quickstart: Running Inference with ONNX Runtime

```python
import json
import numpy as np
from PIL import Image
import onnxruntime as ort

# Load calibration & taxonomy bundles
calib = json.loads(open("calibration_config.json", encoding="utf-8").read())
taxonomy = json.loads(open("taxonomy_bundle.json", encoding="utf-8").read())
classes = taxonomy["CLASSES_38"]
crops = taxonomy["CROPS_14"]
class_to_crop = [crops.index(c.split("___")[0]) for c in classes]

# Load ONNX Web-Hybrid (or INT8 / FP32) model
session = ort.InferenceSession("unified_gated_plant_cnn_web.onnx", providers=["CPUExecutionProvider"])

# Exact 256 -> 224 aspect-ratio-preserving center crop
img = Image.open("leaf_sample.jpg").convert("RGB")
w, h = img.size
if (w, h) != (224, 224):
    scale = 256.0 / min(w, h)
    img = img.resize((max(224, round(w * scale)), max(224, round(h * scale))), Image.Resampling.BILINEAR)
    rw, rh = img.size
    left, top = round((rw - 224) / 2), round((rh - 224) / 2)
    img = img.crop((left, top, left + 224, top + 224))

arr = np.array(img, dtype=np.float32) / 255.0
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
tensor = np.transpose((arr - mean) / std, (2, 0, 1))[np.newaxis, :]

# Run single forward pass
disease_logits, crop_logits, saliency_mask = session.run(None, {"input": tensor})

# Helmholtz Free Energy on unscaled logits (T = 1.0)
l_max = np.max(disease_logits, axis=-1, keepdims=True)
energy = float(-(l_max[0, 0] + np.log(np.sum(np.exp(disease_logits - l_max)))))
is_in_distribution = energy < calib["energy_threshold"]

# Temperature-scaled hierarchical joint conditioning
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)

d_probs = softmax(disease_logits[0] / calib["temperature"])
c_probs = softmax(crop_logits[0] / calib["crop_temperature"])
joint_probs = d_probs * c_probs[class_to_crop]
joint_probs /= np.sum(joint_probs)

pred_disease_idx = int(np.argmax(joint_probs))
pred_crop_idx = int(np.argmax(c_probs))
print(f"Disease: {classes[pred_disease_idx]}, Crop: {crops[pred_crop_idx]}, Energy: {energy:.2f}, ID: {is_in_distribution}")
```

---

## 📜 Citation
```bibtex
@article{kumar2026plantcnn,
  title={Plant Leaf Disease Detection using Pure 2D CNNs with Differentiable Spatial Gating and Conformal Risk Control},
  author={Kumar, Shubham},
  year={2026}
}
```
