---
title: Plant Leaf Disease Detection Using CNN
emoji: 🌿
colorFrom: green
colorTo: green
sdk: static
pinned: false
license: mit
---

# 🌿 Plant Leaf Disease Detection Using CNN

Interactive in-browser edge diagnostic application powered by a **100% Pure 2D CNN (ConvNeXt-V2 with GRN)** and **ONNX Runtime Web (WebGPU / WASM SIMD)**.

### 🔬 Research Highlights
- **100% In-Browser Edge Inference**: Zero server latency or cold-starts. Runs `unified_gated_plant_cnn_web.onnx` (`33.97 MB`, `-68.50%` vs `107.83 MB` PyTorch FP32; `65.31 ms` multithread / `151.07 ms` single-thread CPU; `99.58%` PlantDoc/test top-1 parity) directly in-browser via ONNX Runtime Web with IndexedDB + Service Worker offline caching.
- **Autonomous Spatial Saliency Gating ($M(x)$)**: Differentiable gating attenuates background clutter (floor $\alpha=0.10$, up to $90\%$ attenuation; mean mask activation $\bar{M}=0.3516$ on PlantDoc/test and $0.3552$ on PlantVillage/test, $\sim 64.5\text{--}64.8\%$ mean background attenuation) without external object detectors.
- **Hierarchical Taxonomic Conditioning**: Joint dual-head for **14 crop species** across **8 botanical families** and **38 pathology classes**, achieving **68.22% joint accuracy** (`67.95%` macro-F1, `85.17%` crop accuracy, **98.73% joint taxonomic consistency**) on zero-leakage blind PlantDoc/test ($n=236$, 27 scored classes) and **99.37% joint accuracy** (`99.19%` macro-F1, **99.95% consistency**) on blind PlantVillage/test ($n=10,709$, 38 classes), while cutting out-of-mapping PV-only predictions on PlantDoc/test from `25.42%` to `0.42%` (`1/236`).
- **Split Conformal Risk Control**: Temperature-scaled ($T_d = 1.1085$, $T_c = 1.4322$) APS prediction sets ($\alpha = 0.05$, calibrated $\hat{q} = 0.9998$ on PlantDoc-Calib $n=342$) achieving **98.73% empirical coverage** on PlantDoc/test (mean set size `12.60`, `100.0%` singleton selective accuracy) and **99.99% coverage** on PlantVillage/test (mean set size `7.41`), with marginal PlantDoc ECE reduced from `0.5784` (baseline) to `0.1089` (adaptive ECE `0.0928`) and RAPS narrowing sets to `5.84` at `92.80%` coverage.
- **Free Helmholtz Energy OOD Meter**: Unsupervised familiarity scoring on unscaled logits ($E(x) = -\log \sum_i \exp(z_i)$, calibrated threshold $\tau_E = -6.27$) achieving **0.9860 macro AUROC** vs PlantDoc/test (`4.95%` FPR95) and **0.9947 macro AUROC** vs PlantVillage/test (`1.25%` FPR95) across `38,912` held-out OOD images.
- **Agronomic Treatment Advisory**: Pathogen-accurate `DISEASE_PROFILES_38` protocols (`Oomycete`, `True Fungus`, `Bacteria`, `Virus`, `Arachnid`, `Healthy`) with FRAC/IRAC codes, target sites, organic/chemical/cultural management, and regulatory notes for all 38 supported classes.
