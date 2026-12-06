---
title: Plant Leaf Disease Detection Using CNN
emoji: 🌿
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
license: mit
short_description: Plant Leaf Disease Detection & Treatment
---

# 🌿 Plant Leaf Disease Detection Using CNN

Interactive diagnostic web application powered by a **100% pure 2D CNN (ConvNeXt-V2 with GRN)** across **14 crop species** (**8 botanical families**) and **38 pathology classes**.

### 🔬 Core Scientific Features
- **Autonomous Spatial Saliency Gating ($M(x)$)**: Attenuates background clutter (floor $\alpha=0.10$, up to $90\%$ attenuation; mean $\bar{M}=0.3516$ on PlantDoc/test and $0.3552$ on PlantVillage/test, $\sim 64.5\text{--}64.8\%$ mean clutter suppression) without requiring external object detectors.
- **Hierarchical Taxonomic Conditioning**: Joint dual-head for **14 crop species** (**8 botanical families**) and **38 pathology classes**, achieving **68.22% joint accuracy** (`67.95%` macro-F1, `85.17%` crop accuracy, **98.73% joint taxonomic consistency**) on zero-leakage blind PlantDoc/test ($n=236$) and **99.37% joint accuracy** (**99.95% consistency**) on blind PlantVillage/test ($n=10,709$).
- **Split Conformal Risk Control**: Temperature-scaled ($T_d = 1.1085$, $T_c = 1.4322$) APS prediction sets ($\alpha = 0.05$, $\hat{q} = 0.9998$) achieving **98.73% empirical coverage** on PlantDoc/test (mean set size `12.60`) and **99.99% coverage** on PlantVillage/test (mean set size `7.41`), while reducing marginal PlantDoc ECE from `0.5784` (baseline) to `0.1089`.
- **Free Helmholtz Energy OOD Meter**: Unsupervised detection of non-crop or unidentifiable inputs ($E(x)$ on unscaled logits, $\tau_E = -6.27$; **0.9860 macro AUROC** vs PlantDoc/test and **0.9947** vs PlantVillage/test across `38,912` OOD images).
- **Agronomic Treatment Advisory**: Pathogen-accurate `DISEASE_PROFILES_38` management protocols (`Oomycete`, `True Fungus`, `Bacteria`, `Virus`, `Arachnid`, `Healthy`) for all 38 supported disease classes.
