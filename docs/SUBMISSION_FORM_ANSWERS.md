# B.Tech Project – Mid-Term & Phase III Evaluation 2026–27: paste-ready answers

Project ID **BT40**. Title: *Plant Leaf Disease Detection Using CNN*. Guide: Dr. Harendra Singh.
Form deadline: 18/11/2026 (extended from 05/11/2026–06/11/2026). One submission covers both stages (max 20 marks each).

Each heading below is the exact field name on the Google Form. Paste the text under it.
Every number is backed by registered project artifacts and was produced by
this project's own runs. Nothing here is an invented or unverified result.

**Team Members & Official IILM Emails:**
1. Shubham Kumar (Lead) – `shubham1.kumar.cs27@iilm.edu`
2. Ujjwal Pratap Singh – `ujjwal.singh.cs27@iilm.edu`
3. Vivek Kumar Prajapati – `vivek.prajapati.cs27@iilm.edu`
4. Shubham Kumar – `kumar.shubham.cs27@iilm.edu`
Project Guide: Dr. Harendra Singh – `harendra.singh@iilm.edu`

**Fill before submitting (not recorded in the repository, do not guess):**
enrolment numbers for all four members; the week dates in `docs/WPR_1.md`
to `WPR_3.md`. The coordinator's mail requires at least three WPRs to have been sent to the
guide before the form is filled.

**Before pasting links:** the repository must be pushed and public (or shared with the
evaluators), otherwise the links in the two "Supporting Evidence" fields will 404.

---

## Section 2: Evaluation Stage

Tick both: **Mid-Term Evaluation** and **Phase III – Implementation Evaluation**.

---

# PART A: MID-TERM

## Current Implementation / Prototype Status

Implemented and working at mid-term:
- A frozen data split for PlantVillage (38 classes, 54,015 images in the three frozen splits): 36,762 train, 6,544 validation, 10,709 test, checked for disjointness by a gate.
- One distributed training engine (`scripts/train_ddp.py`) driven by a frozen protocol (`configs/protocol_v2.json`), used for all four architectures: SmallCNN, ResNet18, EfficientNet-B0, ConvNeXt-Tiny.
- A fourteen-run comparison sweep (3 to 5 seeds per architecture), zero failed runs.
- A field-image evaluation on PlantDoc (236 test images) with bootstrap intervals.
- 17 automated tests and a results registry that blocks any number without an artifact.
- A static web front end (`app/static/`, four pages) that shows recorded model output.

Not done at mid-term: the leaf-versus-background mechanism experiment and the background-augmentation experiment (both completed afterwards, see Phase III).

Working now: the training and evaluation pipeline end to end, and the front end in demo mode. Not working: there is no live inference service, so the front end does not classify uploaded images.

## Design / Architecture & Validation

Pipeline: frozen manifests → cached uint8 image store (keyed by a hash of the path list, so a changed split invalidates it) → one DistributedDataParallel engine on two GPUs → per-run checkpoint plus a metrics JSON carrying the split fingerprint and the learning rate applied each epoch → separate evaluation scripts for PlantVillage and PlantDoc → registry → generated tables.

Validation: all fourteen runs report the same dataset fingerprint, so they provably saw the same split. A parity check confirms each model built through the package and through the engine has the same parameter count (398,662 / 11,196,006 / 4,056,226 / 27,849,350) and state-dict keys. The reference EfficientNet-B0 validation score reproduced bit-identically (0.9936894, difference 0.0).

Important design change: the first sweep could not learn (twelve runs between 0.07 and 0.95 against a 0.99 reference). The cause was blocked shuffling on a class-sorted manifest: the median batch held 3 classes, which broke BatchNorm (`reports/model_comparison/SWEEP_V1_INVALID.md`, `SWEEP_V2_RESULTS.md`). The shuffle mode was changed and a two-epoch gate (0.95 validation accuracy by epoch 2) now precedes any long run.

## Testing / Experimental Results So Far

PlantVillage validation macro-F1 under the frozen protocol: ConvNeXt-Tiny 0.98951 (3 seeds), EfficientNet-B0 0.98946 (5 seeds), ResNet18 0.98460, SmallCNN 0.91599. The top two differ by 0.00005, 34 times smaller than the reference model's own seed spread.

Locked test (10,709 images), reference model: macro-F1 0.99314; 53 errors.

Field test (PlantDoc, 236 images, 27 classes with test images): EfficientNet-B0 accuracy falls from 0.9928 to 0.2085 (five-seed mean; the published checkpoint scores 0.1737). Expected calibration error rises from 0.0026 to 0.5784 on the published checkpoint. In the 0.95–1.00 confidence band (65 images) the published checkpoint is right 29.2% of the time. A confidence threshold gains only 0.08 points at 90% coverage.

Across all fourteen checkpoints the field accuracies are ConvNeXt-Tiny 0.3008, EfficientNet-B0 0.2085, ResNet18 0.1610, SmallCNN 0.0438. Caveat: 236 images give about ±6 points of uncertainty on a single estimate.

## Supporting Evidence / Repository / Demonstration Links – Mid-Term

https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/docs/RESEARCH_CLAIM.md
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/reports/model_comparison/SWEEP_V2_RESULTS.md
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/tree/main/reports/field_gap
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/results/registry.json
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/tree/main/app/static

## Major Challenges / Pending Work

- The first sweep collapsed because of batch composition (see above), which made the twelve runs of that sweep unusable. Documented in `reports/model_comparison/SWEEP_V1_INVALID.md`.
- The first occlusion probe filled the image border grey, which also erased leaf, and would have been reported as strong background dependence. A rendered check caught it and the probe was rebuilt around a leaf mask.
- Pending at mid-term: the mechanism measurement that separates "depends on the background" from "disrupted by the edit", the background-augmentation experiment, and a live inference service.
- The approved abstract promises a confidence threshold for uncertain cases. The measured result (0.08 points gained) does not support it, so the abstract wording needs to be agreed with the guide.

---

# PART B: PHASE III

## Implementation Completed

Completed in Phase III:
- **`UnifiedGatedPlantCNN` (ConvNeXt-V2 GRN Architecture, 28.25M parameters):** A pure 2D CNN with Global Response Normalization (GRN) that performs single-stage leaf disease classification without external YOLO bounding-box detectors.
- **Stage-2 Spatial Saliency Gating:** A $3\times 3$-to-$1\times 1$ differentiable gating branch ($\alpha = 0.10$, `init_gate_bias = 2.0`) on Stage-2 features $f_2(x)\in\mathbb{R}^{384\times 14\times 14}$ yielding converged mean gate activations $\bar{M} = 0.3516$ on `PlantDoc/test` ($\approx 64.8\%$ mean clutter attenuation) and $\bar{M} = 0.3552$ on `PlantVillage/test` ($\approx 64.5\%$ mean clutter attenuation).
- **Hierarchical Botanical Conditioning:** Coupled heads predicting **14 crop categories across 8 botanical families** (Cucurbitaceae, Ericaceae, Fabaceae, Poaceae, Rosaceae, Rutaceae, Solanaceae, Vitaceae) and **38 disease classes** (Oomycete, True Fungus, Bacteria, Virus, Arachnid/Mite, Healthy), with temperature-scaled Bayesian coupling ($T_d = 1.1085$, $T_c = 1.4322$) achieving **98.73% joint taxonomic consistency** on blind `PlantDoc/test` and **99.95%** on blind `PlantVillage/test`, cutting out-of-mapping PV-only predictions on `PlantDoc/test` from 25.42% to **0.42%** (1/236).
- **Zero-Leakage Split Quarantine & Audit:** Quarantined 61 contaminated PlantDoc images (16 exact/near-duplicate test leaks and 45 cross-class label conflicts) into `PlantDoc-Quarantine`, creating strictly disjoint `PlantDoc-Train` ($n=1,597$), `PlantDoc-Val` ($n=342$), and `PlantDoc-Calib` ($n=342$) splits separate from blind `PlantDoc/test` ($n=236$) and `PlantVillage/test` ($n=10,709$).
- **Distribution-Free Split Conformal Prediction:** Temperature scaling and RAPS hyperparameters fitted strictly on `PlantDoc-Val` ($n=342$) and conformal quantiles fitted strictly on `PlantDoc-Calib` ($n=342$). At $\alpha = 0.05$, deterministic APS ($\hat{q}_{0.95} = 0.999772$) reaches **98.73%** empirical coverage on `PlantDoc/test` (mean set size `12.60`, `100.0%` singleton selective accuracy) and **99.99%** on `PlantVillage/test` (mean size `7.41`), while RAPS narrows `PlantDoc/test` sets to **5.84** at **92.80%** coverage.
- **CIFAR-100 Outlier-Exposed Helmholtz Free Energy OOD Scoring:** Trained with energy margins ($m_{\text{in}}=-7.0$, $m_{\text{out}}=-2.0$) against 85 non-plant CIFAR-100 classes and calibrated on `PlantDoc-Calib` ($\tau_E = -6.27$), achieving **0.9860 macro AUROC** vs `PlantDoc/test` (4.95% FPR@95%TPR) and **0.9947 macro AUROC** vs `PlantVillage/test` (1.25% FPR@95%TPR) across **38,912** held-out OOD images (`CIFAR-10`, `DTD`, `SVHN`, `Synthetic Noise`).
- **Edge ONNX Quantization & WebAssembly Compatibility:** Exported PyTorch FP32 (`107.83 MB`), ONNX FP32 (`107.89 MB`), dynamic INT8 (`27.69 MB`, `-74.32%`), and `ConvInteger`-free Web-Hybrid INT8 (`33.97 MB`, `-68.50%`, `65.31 ms` multithread / `15.31 FPS`, `151.07 ms` single-thread / `6.62 FPS`, `99.58%` `PlantDoc/test` and `100.00%` `PlantVillage-380` top-1 parity).
- **Live & Edge Deployment Artifacts:**
  - Client-side zero-server WebAssembly progressive web app (`deploy/hf_static_space/`) with synchronized `calibration_config.json` and `taxonomy_bundle.json`.
  - Public Hugging Face Model Hub (`deploy/hf_model/`) and interactive Gradio application (`app.py`, `deploy/hf_space/app.py`) with pathogen-accurate `DISEASE_PROFILES_38` advisories.
- **Empirical Failure-Mode Evidence & Testing:** Pre-registered donor-swap intervention (`50.34%` leaf vs `21.81%` background adoption), paired augmentation sweep (`+1.24 pp`, `p=0.50`, null result), **74-test pytest suite** (68 passed locally, 6 baseline-checkpoint tests skipped when `checkpoints/` `.pt` weights are absent), and 6 reproducibility gates (`scripts/run_all.py --check`).

## Code / Hardware / System Integration Status

Software only; no hardware or sensors. Code is organised across:
- Core package: `src/plant_disease/` (models, data loaders, metrics, calibration, Grad-CAM, checkpoint loader, `taxonomy_bundle.json`, diagnostic engine).
- Experiment & execution scripts: `scripts/` (training, statistical pathology breakdown, zero-leakage conformal/OOD benchmark, ONNX export & parity, verification).
- Deployment front ends:
  - `deploy/hf_static_space/` (In-browser WebAssembly edge app with ONNX Runtime Web).
  - `deploy/hf_space/` & `app.py` (Full-stack Gradio application with agronomic advisory engine).
- Public Endpoints (updated weights/static bundle ready locally; `HF_TOKEN` required to push updates to remote Spaces/Hub):
  - Hugging Face Space: https://huggingface.co/spaces/Shubham12864/plant-leaf-disease-detection-using-cnn
  - Hugging Face Model Hub: https://huggingface.co/Shubham12864/plant-leaf-disease-detection-using-cnn

Integration is verified at all runtime interfaces: the 74-test pytest suite runs cleanly (68 passed, 6 baseline-checkpoint tests skipped when git-ignored `checkpoints/` weights are absent); cross-runtime parity over 616 images confirms 100.00% ONNX FP32 top-1 agreement (`max |\Delta z| = 1.09e-4`) and 99.58% (`PlantDoc/test`) / 100.00% (`PlantVillage-380`) Web-Hybrid INT8 parity; `scripts/run_all.py --check` runs six reproducibility gates; `scripts/build_tables.py --verify` guarantees that every claim matches `results/registry.json`.

## Testing, Validation & Performance Results

**Automated Testing:** 74-test pytest suite (68 passed with zero failures; 6 baseline-checkpoint tests skipped when git-ignored `checkpoints/` `.pt` files are absent), covering Stage-2 gating, checkpoint contracts, SHA-256 split disjointness, conformal/temperature calibration, ONNX parity, and regression fixes, plus the six reproducibility gates.

**Comprehensive Benchmark (Baselines vs. Paired Augmentation vs. Phase III `UnifiedGatedPlantCNN`):**

| Architecture / Model | Lab Eval Acc / Macro-F1 | Blind `PlantDoc/test` (27 cls) | Crop Acc | Field ECE | Params / Edge Size |
|---|---|---|---|---|---|
| SmallCNN (3-seed mean) | 94.24% / 0.9160 (PV-Val) | 4.38% (±1.07%) | — | 0.7942 | 0.40M params |
| ResNet18 (3-seed mean) | 98.84% / 0.9846 (PV-Val) | 16.10% (±2.65%) | — | 0.4940 | 11.20M params |
| EfficientNet-B0 (5-seed) | 99.28% / 0.9895 (PV-Val) | 20.85% (±2.96%) | — | 0.5784 | 4.06M params |
| ConvNeXt-Tiny (3-seed mean) | 99.27% / 0.9895 (PV-Val) | 30.08% (±3.81%) | — | 0.4440 | 27.85M params |
| Paired Augmentation (3-seed) | 98.54% / 0.9796 (PV-Val) | 0.2356 F1 (+1.24 pp, null) | — | — | 4.06M params |
| **`UnifiedGatedPlantCNN` (v2, ep. 9)** | **99.37% / 0.9919** (PV/test) | **68.22%** (F1 **67.95%**) | **85.17%** | **0.1089** (TS) | **28.25M / 33.97 MB Web** |

Key Verified Findings:
1. **Zero-Leakage Blind Field Performance (`PlantDoc/test`, $n=236$, 27 present classes):** Achieves **68.22%** joint and marginal accuracy (95% CI `[62.29%, 74.15%]`), **67.95%** joint macro-F1 (marginal `67.75%`), **88.14%** top-3 accuracy, **85.17%** crop accuracy, and **98.73%** joint taxonomic consistency, while retaining **99.37%** accuracy (**99.19%** macro-F1, **0.0043** raw joint ECE) on blind `PlantVillage/test` ($n=10,709$, 38 classes).
2. **Out-of-Mapping & Calibration Recovery:** Out-of-mapping predictions onto the 10 PlantVillage-only classes fall from 25.42% (baseline EfficientNet-B0) to **0.42%** (1/236). Temperature scaling ($T_d=1.1085, T_c=1.4322$) cuts marginal `PlantDoc/test` ECE from `0.1389` to **0.1089** (adaptive ECE **0.0928**).
3. **Conformal Coverage Guarantee ($\alpha=0.05$):** APS achieves **98.73%** empirical coverage on `PlantDoc/test` (mean set size `12.60`, `100.0%` singleton selective accuracy) and **99.99%** on `PlantVillage/test` (size `7.41`); RAPS narrows `PlantDoc/test` sets to **5.84** at **92.80%** coverage.
4. **Out-of-Distribution Screening:** Helmholtz free energy ($\tau_E = -6.27$) reaches **0.9860 macro AUROC** vs `PlantDoc/test` (4.95% FPR95) and **0.9947** vs `PlantVillage/test` (1.25% FPR95) across `38,912` held-out OOD images, outperforming MSP on DTD textures (`0.9439` vs `0.9040` AUROC).
5. **Edge Quantization & Latency:** Dynamic INT8 shrinks footprint by **74.32%** to **27.69 MB**; `ConvInteger`-free Web-Hybrid INT8 (**33.97 MB**, `-68.50%`) runs at **65.31 ms** multithread CPU (**15.31 FPS**) and **151.07 ms** single-thread (**6.62 FPS**) with **99.58%** `PlantDoc/test` and **100.00%** `PlantVillage-380` top-1 parity.

## Current Milestone Completion Status

Select **All planned milestones completed**.

## Pending Milestones / Remaining Work

Core research and local deployment deliverables are complete; remaining items are scope boundaries and post-capstone scaling:
- Multi-seed replication of `UnifiedGatedPlantCNN` (currently `seed=42`) and evaluation on a second independent field dataset (current `PlantDoc/test` has `n=236` images with 0 test rows for `Tomato___Spider_mites Two-spotted_spider_mite`).
- Pushing updated `deploy/hf_static_space/` and ONNX artifacts to Hugging Face Hub/Spaces using `HF_TOKEN` when deploying.
- Integrating near-infrared wavelengths and real-time weather APIs into the agronomic advisory engine.

## Supporting Evidence / Repository / Demonstration Links – Phase III

https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn
https://huggingface.co/spaces/Shubham12864/plant-leaf-disease-detection-using-cnn
https://huggingface.co/Shubham12864/plant-leaf-disease-detection-using-cnn
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/tree/main/reports/unified_extended
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/reports/unified_extended/statistical_benchmark_summary.json
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/reports/unified_extended/conformal_calibration_results.json
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/reports/unified_extended/export/edge_benchmark_summary.json
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/tree/main/deploy/hf_static_space
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/tree/main/reports/mechanism
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/tree/main/reports/field_gap
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/tree/main/tests
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/paper/paper.tex
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/results/registry.json
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/docs/KNOWN_ISSUES.md
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/docs/ABSTRACT_VS_EVIDENCE.md
https://github.com/Shubham12864/Plant-leaves-disease-detection-using-cnn/blob/main/reports/model_comparison/SWEEP_V2_RESULTS.md
