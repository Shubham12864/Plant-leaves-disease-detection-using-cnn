# Plant Leaf Disease Detection Using CNN: From Lab Accuracy to Field Reliability

A research project and edge-AI diagnostic pipeline addressing the **lab-to-field generalization gap** in agricultural computer vision. Baseline CNNs trained solely on controlled studio imagery (PlantVillage) reach ~99% accuracy indoors but collapse to 17.37%–30.08% on unstructured field photographs (PlantDoc), while emitting overconfident errors (ECE 0.5784 on published EfficientNet-B0).

To resolve this failure mode under a strictly **zero-leakage split protocol**, this repository presents **`UnifiedGatedPlantCNN`** (`28,250,165` parameters)—a single-stage ConvNeXt-V2 Global Response Normalization (GRN) architecture with differentiable Stage-2 spatial saliency gating, hierarchical conditioning across **14 crop categories in 8 botanical families** and **38 pathology classes**, split conformal risk control (APS/RAPS/THR), CIFAR-100 outlier-exposed Helmholtz free-energy OOD screening, and Web-Hybrid ONNX edge deployment.

---

## Live Deployments & Weights

- **Interactive Edge Web App (PWA / Static Space)**: [`deploy/hf_static_space/`](deploy/hf_static_space/README.md) · [Hugging Face Space](https://huggingface.co/spaces/Shubham12864/plant-leaf-disease-detection-using-cnn)
  - *Runs client-side via `onnxruntime-web` using `unified_gated_plant_cnn_web.onnx` (`33.97 MB`, `-68.50%`, `ConvInteger`-free) with synchronized `calibration_config.json` and `taxonomy_bundle.json`.*
- **Model Hub & Gradio App**: [`deploy/hf_model/`](deploy/hf_model/README.md) · [`app.py`](app.py) · [Hugging Face Model Hub](https://huggingface.co/Shubham12864/plant-leaf-disease-detection-using-cnn)
  - *Published live on 2026-12-06 via `scripts/push_to_huggingface.py`: updated weights (`.pt`), ONNX FP32/INT8/Web graphs, `calibration_config.json`, `taxonomy_bundle.json`, and the offline-capable static PWA Space are live on Hugging Face.*

---

## Verified Research Benchmarks (`results/registry.json`)

Every number below traces directly to [`results/registry.json`](results/registry.json) and `reports/unified_extended/*`.

| Evaluation Dimension | Baseline Lab (PV-Val / PV-test) | Baseline Field (`PlantDoc/test`, $n=236$) | **`UnifiedGatedPlantCNN` (v2, ep. 9)** |
| :--- | :---: | :---: | :---: |
| **Blind `PlantDoc/test` Joint Acc (27 cls)** | — | 20.85% (B0 5-seed) / 30.08% (CNX 3-seed) | **68.22%** (`95% CI [62.29%, 74.15%]`) |
| **Blind `PlantDoc/test` Joint Macro-F1 (27 cls)** | — | 17.98% (B0 pub.) | **67.95%** (`95% CI [60.47%, 72.39%]`) |
| **Blind `PlantDoc/test` Crop Accuracy** | — | — | **85.17%** (`13` present crops / `14` categories) |
| **Joint Taxonomic Consistency (`PD/test` / `PV/test`)** | — | — | **98.73%** / **99.95%** |
| **Blind `PlantVillage/test` Joint Acc / Macro-F1 (38 cls)** | 99.51% / 99.31% (B0 pub.) | — | **99.37%** / **99.19%** (`n=10,709`) |
| **Out-of-Mapping `PV-only-10` Rate (`PD/test`)** | — | 25.42% (B0 pub.) | **0.42%** (`1/236`) |
| **Field Calibration ECE (`PD/test`)** | 0.0022 (B0 PV-test) | 0.5784 (B0 pub.) / 0.4440 (CNX) | **0.1089** marg. TS (adaptive **0.0928**) |
| **Stage-2 Spatial Gate Mean $\bar{M}(x)$** | — | — | **0.3516** (`PD/test`), **0.3552** (`PV/test`) |
| **Split Conformal APS ($\alpha=0.05$, `PD/test`)** | — | — | **98.73%** coverage (mean size **12.60**) |
| **Split Conformal RAPS ($\alpha=0.05$, `PD/test`)** | — | — | **92.80%** coverage (mean size **5.84**) |
| **Helmholtz Free-Energy OOD Macro AUROC** | — | — | **0.9860** vs `PD/test` / **0.9947** vs `PV/test` |

---

## Architecture & Pipeline

```text
Input Image (224x224x3, 256 -> 224 aspect-ratio-preserving center crop)
         │
         ▼
[ConvNeXt-V2 Backbone with GRN]  (28,250,165 params total)
Stage 0 (96-d) ──► Stage 1 (192-d) ──► Stage 2 (384-d, 14x14)
                                              │
                                              ▼
                         [Stage-2 Spatial Saliency Gate]
                         Conv3x3(384->96) -> GN(1) -> GELU -> Conv1x1 -> Sigmoid
                         F_gated = F * (0.10 + 0.90 * M(x))
                         M_mean = 0.3516 (PD/test), 0.3552 (PV/test)
                                              │
                                              ▼
                                       Stage 3 + GAP (768-d)
                                              │
                                              ▼
                         [Hierarchical Conditioned Dual Head]
                         ├── Crop Head (14 categories / 8 botanical families)
                         │   85.17% PD/test | 99.81% PV/test Acc
                         └── Conditioned Disease Head (38 pathology classes)
                             68.22% PD/test | 99.37% PV/test Joint Acc
                                              │
                                              ▼
                         [Calibration, Conformal & Helmholtz OOD]
                         ├── Temp-Scaled Joint Bayes (T_d=1.1085, T_c=1.4322)
                         ├── Split Conformal APS (98.73%) / RAPS (5.84 size)
                         └── Free Energy E(x) = -logsumexp(z) (tau_E = -6.27, 0.9860 AUROC)
```

1. **Zero-Leakage Data Quarantine & Splits:** Quarantined 61 contaminated PlantDoc images (`16` exact/near-duplicate test leaks + `45` cross-class label conflicts), leaving disjoint `PlantDoc-Train` (`1,597`), `PlantDoc-Val` (`342`, checkpoint selection + temperature/RAPS tuning), `PlantDoc-Calib` (`342`, conformal quantiles + $\tau_E$), and blind `PlantDoc/test` (`236`, 27 present classes; 11 classes zero-support incl. `Tomato___Spider_mites`), alongside `PlantVillage` (`36,762` train / `6,544` val / `10,709` blind test).
2. **Stage-2 Spatial Attention Gating:** Suppresses background clutter internally without external YOLO bounding boxes, reducing mean activation to $\bar{M}=0.3516$ on `PlantDoc/test` (~64.8% clutter attenuation).
3. **Hierarchical Botanical Conditioning:** Couples 14 crop categories across 8 botanical families (`Cucurbitaceae`, `Ericaceae`, `Fabaceae`, `Poaceae`, `Rosaceae`, `Rutaceae`, `Solanaceae`, `Vitaceae`) with 38 pathology classes spanning Oomycete, Ascomycota/Basidiomycota fungal, bacterial, viral, and arachnid mite agents.
4. **Split Conformal & Energy OOD Guard:** Trained with CIFAR-100 (85 non-plant classes) Outlier Exposure (`m_in=-7.0`, `m_out=-2.0`), achieving **0.9860 macro AUROC** (`4.95%` FPR@95%TPR) vs `PlantDoc/test` across **38,912** held-out OOD images (`CIFAR-10`, `DTD`, `SVHN`, `Synthetic Noise`), including `0.9439` AUROC vs `0.9040` MSP on DTD textures.

---

## Edge ONNX & CPU Runtime Benchmarks

Measured over 25 warmup runs + 200 timed iterations on CPU, with logit parity verified across 616 images (`236` `PlantDoc/test` + `380` stratified `PlantVillage/test`) in [`reports/unified_extended/export/edge_benchmark_summary.json`](reports/unified_extended/export/edge_benchmark_summary.json):

| Runtime | Precision | Size | Reduction | 1-Thread CPU | Multithread CPU | Multithread FPS | `PD/test` / `PV-380` Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch** | FP32 | 107.83 MB | 0.00% | 237.15 ms | 74.90 ms | 13.35 FPS | Ref (`67.37%` PIL) / Ref (`99.47%`) |
| **ONNX Runtime** | FP32 | 107.89 MB | -0.05% | 213.51 ms | 81.68 ms | 12.24 FPS | **100.00%** / **100.00%** |
| **ONNX Runtime** | Dynamic INT8 | **27.69 MB** | **74.32%** | 335.00 ms | 320.19 ms | 3.12 FPS | 99.15% / 99.74% |
| **ONNX Web-Hybrid** | **MatMul INT8** | **33.97 MB** | **68.50%** | **151.07 ms** | **65.31 ms** | **15.31 FPS** | **99.58%** / **100.00%** |

*Web-Hybrid (`unified_gated_plant_cnn_web.onnx`) eliminates `ConvInteger` operators (`web_conv_integer_absent = true`) for browser WebAssembly/WebGPU compatibility while beating PyTorch FP32 CPU latency.*

---

## Pre-Registered Baseline Sweep (H1–H4)

Before building `UnifiedGatedPlantCNN`, four baseline architectures (`SmallCNN`, `ResNet18`, `EfficientNet-B0`, `ConvNeXt-Tiny`) were benchmarked across 14 `protocol_v2` runs under pre-registered hypotheses in [`docs/RESEARCH_CLAIM.md`](docs/RESEARCH_CLAIM.md):

| | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Field accuracy is far below lab accuracy | **Confirmed** | 0.9928 to 0.2085 over 5 seeds (0.1737 published B0); all 27 mapped classes drop |
| H2 | The gap is partly background dependence | **Partially supported** | Leaf swap moves prediction 50.3%, background swap 21.8%, chance 2.6%, control 4.4% |
| H3 | Background augmentation closes the gap | **Not supported** | 6 paired runs: field macro-F1 +1.24 pp, 95% CI [-3.32, +5.80] (`p=0.50`); lab cost -0.87 pp |
| H4 | Nominal confidence bounds deployable accuracy | **Confirmed** | Baseline ECE 0.0026 to 0.5784; abstention at 90% coverage gains only 0.08 pp |

Details: [field gap](reports/field_gap/FIELD_GAP_RESULTS.md), [mechanism](reports/mechanism/MECHANISM_RESULTS.md), [augmentation](reports/mechanism/S19_BACKGROUND_AUGMENTATION_RESULTS.md), [usefulness and calibration](reports/field_gap/USEFULNESS_RESULTS.md), and [sweep v2](reports/model_comparison/SWEEP_V2_RESULTS.md).

---

## Current Status

| Area | State |
|---|---|
| Evidence, split freeze, label mapping, 61-row quarantine | Done |
| Fair four-model comparison (14 runs) & H1–H4 verdicts | Done |
| `UnifiedGatedPlantCNN` v2 (epoch 9, `seed=42`) | Done (68.22% PD/test, 99.37% PV/test) |
| Zero-leakage split conformal (APS/RAPS/THR) & OOD (38,912 imgs) | Done (98.73% APS cov., 0.9860 OOD AUROC) |
| ONNX FP32 / INT8 / Web-Hybrid export & 616-img parity | Done (33.97 MB Web-Hybrid, 65.31 ms, 99.58% parity) |
| Automated pytest suite & reproducibility gates | Done (74-test suite: 68 passed, 6 baseline-checkpoint skips; 6 gates in `run_all.py --check`) |
| Paper, thesis, submission report, defect register | Done (`paper/paper.pdf`, `thesis/submission/build/main.pdf`) |
| Hugging Face Model Hub & Static PWA Space (`deploy/`) | Done (published live via `scripts/push_to_huggingface.py`) |

---

## Quickstart & Reproduction

```bash
# Install locked environment
pip install -r requirements.lock

# Run the 74-test suite (68 pass locally; 6 skip if baseline .pt files absent) and 6 gates
python -m pytest tests/ -q
python scripts/build_tables.py --verify
python scripts/run_all.py --check

# Re-run Phase III blind test breakdown, conformal/OOD benchmark, and ONNX parity
python scripts/statistical_pathology_breakdown.py
python scripts/calibrate_conformal_unified.py
python scripts/export_onnx.py

# Verify documentation & link consistency
bash scripts/verify-submission-docs.sh
bash scripts/verify-report-pdf.sh
bash scripts/verify_readme_links.sh

# Diagnose a sample leaf image locally or launch the Gradio UI
python scripts/diagnose_leaf.py deploy/hf_static_space/samples/tomato_early_blight.jpg
python app.py
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `src/plant_disease/` | `UnifiedGatedPlantCNN`, ConvNeXt-V2 GRN, `calibration.py`, `diagnostic_engine.py`, `taxonomy.py`, `taxonomy_bundle.json` |
| `scripts/` | Training, `statistical_pathology_breakdown.py`, `calibrate_conformal_unified.py`, `export_onnx.py`, `diagnose_leaf.py`, verification scripts |
| `deploy/` | Hugging Face Model Hub card, Gradio Space, and Static WebAssembly PWA suite |
| `notebooks/` | Interactive Kaggle/Jupyter notebooks including `16_Unified_Gated_CNN_Extended_Pretraining.ipynb` |
| `tests/` | Automated test suite (74 unit, contract, split, calibration, and regression tests) |
| `configs/` | Frozen protocol (`protocol_v2.json`) and data contract (`data_contract.yaml`) |
| `data/manifests/` | Frozen splits, PlantDoc label mapping (raw images are not committed) |
| `results/registry.json` | Single source of truth tying every reported number to its artifact |
| `reports/` | Empirical benchmarks, `unified_extended/` outputs, confusion matrices, generated tables |
| `docs/` | Hypotheses (`RESEARCH_CLAIM.md`), defect & resolution register (`KNOWN_ISSUES.md`), submission answers |
| `paper/` & `thesis/` | IEEE conference paper (`paper/paper.tex`) and thesis/submission LaTeX sources |

Datasets and large model weights are not committed to git; see [`data/README.md`](data/README.md) and [`configs/data_contract.yaml`](configs/data_contract.yaml). Local third-party API attribution notices (arXiv, OpenAlex, ChEMBL, PubChem, UniProt) are stored under `.licenses/`.

## Licence

Code is released under the [MIT licence](LICENSE). PlantVillage and PlantDoc remain separate datasets under their respective licences.
