"""Regression tests for CodeRabbit Iteration 1 blocking fixes."""
import ast
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from plant_disease.models.unified_gated_cnn import UnifiedGatedPlantCNN


def _extract_cell_source(nb_dict: dict, idx: int) -> str:
    return "".join(nb_dict["cells"][idx]["source"])


def test_kaggle_automator_raises_on_nonzero_or_empty_status(monkeypatch):
    import kaggle_pipeline_automator as kpa

    monkeypatch.setattr(kpa, "build_kaggle_env", lambda: {"KAGGLE_API_TOKEN": "dummy"})
    monkeypatch.setattr(kpa, "_resolve_executable", lambda name: f"/usr/bin/{name}")

    def _fail_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], returncode=1, stdout="", stderr="401 Unauthorized")

    monkeypatch.setattr(subprocess, "run", _fail_run)
    with pytest.raises(RuntimeError, match="401 Unauthorized"):
        kpa.get_kernel_status("phase-2-photometric-domain-adaptation")

    def _empty_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], returncode=0, stdout="   ", stderr="cli warning")

    monkeypatch.setattr(subprocess, "run", _empty_run)
    with pytest.raises(RuntimeError, match="no status"):
        kpa.get_kernel_status("phase-2-photometric-domain-adaptation")

    def _ok_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0],
            returncode=0,
            stdout='shubhamkumar12864/slug has status "KernelWorkerStatus.COMPLETE"\n',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _ok_run)
    assert kpa.get_kernel_status("phase-2-photometric-domain-adaptation") == "COMPLETE"


def test_kaggle_automator_download_outputs_captures_stderr_and_rejects_blank_creds(tmp_path: Path, monkeypatch):
    import kaggle_pipeline_automator as kpa

    # 1. Whitespace-only token / username / key in kaggle.json must NOT set KAGGLE_API_TOKEN=""
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))

    kaggle_json = tmp_path / "kaggle.json"
    kaggle_json.write_text(json.dumps({"token": "   \t  "}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Kaggle credentials not found"):
        kpa.build_kaggle_env()

    kaggle_json.write_text(json.dumps({"username": "  ", "key": "abc"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Kaggle credentials not found"):
        kpa.build_kaggle_env()

    # Whitespace-only token falls through to valid username/key without polluting KAGGLE_API_TOKEN
    kaggle_json.write_text(json.dumps({"token": "   ", "username": "alice", "key": "secret"}), encoding="utf-8")
    env_user = kpa.build_kaggle_env()
    assert "KAGGLE_API_TOKEN" not in env_user

    # Valid value gets stripped cleanly
    expected_val = "clean_123"
    kaggle_json.write_text(json.dumps({"token": f"  {expected_val}  "}), encoding="utf-8")
    env_tok = kpa.build_kaggle_env()
    assert env_tok["KAGGLE_API_TOKEN"] == expected_val

    # 2. download_kernel_outputs captures stderr/stdout and raises RuntimeError on failure/timeout
    monkeypatch.setattr(kpa, "build_kaggle_env", lambda: {"KAGGLE_API_TOKEN": "dummy"})
    monkeypatch.setattr(kpa, "_resolve_executable", lambda name: f"/usr/bin/{name}")

    def _fail_download(*args, **kwargs):
        assert kwargs.get("capture_output") is True
        assert kwargs.get("text") is True
        assert kwargs.get("check") is False
        return subprocess.CompletedProcess(args[0], returncode=1, stdout="", stderr="403 Forbidden: kernel private")

    monkeypatch.setattr(subprocess, "run", _fail_download)
    with pytest.raises(RuntimeError, match="403 Forbidden: kernel private"):
        kpa.download_kernel_outputs("phase-2-photometric-domain-adaptation", tmp_path / "out")

    def _timeout_download(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 120)

    monkeypatch.setattr(subprocess, "run", _timeout_download)
    with pytest.raises(RuntimeError, match="Failed to download Kaggle kernel outputs"):
        kpa.download_kernel_outputs("phase-2-photometric-domain-adaptation", tmp_path / "out")

    def _ok_download(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], returncode=0, stdout="Downloaded 2 files\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _ok_download)
    assert kpa.download_kernel_outputs("phase-2-photometric-domain-adaptation", tmp_path / "out") == "Downloaded 2 files"


def test_notebook_builder_no_import_side_effects_and_cells_valid(repo: Path):
    nb_tracked = repo / "notebooks" / "16_Unified_Gated_CNN_Extended_Pretraining.ipynb"
    nb_kaggle = repo / "kaggle_extended" / "16_Unified_Gated_CNN_Extended_Pretraining.ipynb"

    before_tracked = nb_tracked.read_bytes()
    before_kaggle = nb_kaggle.read_bytes()
    assert before_tracked == before_kaggle

    mod = importlib.import_module("build_unified_extended_pretrain_notebook")
    importlib.reload(mod)

    assert nb_tracked.read_bytes() == before_tracked
    assert nb_kaggle.read_bytes() == before_kaggle

    built = mod.build_notebook()
    assert json.loads(before_tracked.decode("utf-8")) == built

    code_cells = [c for c in built["cells"] if c["cell_type"] == "code"]
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        compile(src, f"notebook_cell_{idx}", "exec")

    # Verify unused imports (sys, csv, glob) were removed from cell 2 (code cell 0)
    cell2_tree = ast.parse("".join(code_cells[0]["source"]))
    imported_names = {
        alias.name
        for node in ast.walk(cell2_tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert {"sys", "csv", "glob"}.isdisjoint(imported_names)

    # Verify strict=True on zip(y_pred_d, y_pred_c, strict=True) and weights_only=True on reload
    cell9_src = "".join(code_cells[7]["source"])
    assert "zip(y_pred_d, y_pred_c, strict=True)" in cell9_src
    cell10_src = "".join(code_cells[8]["source"])
    assert 'torch.load(save_path, map_location="cpu", weights_only=True)' in cell10_src


def test_notebook_nan_sha256_and_plantdoc_split_quarantine(tmp_path: Path, repo: Path):
    mod = importlib.import_module("build_unified_extended_pretrain_notebook")
    nb = mod.build_notebook()
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]

    # Compile and execute helper prefix of cell 4 (taxonomy) and cell 5 (up to load_pd_records)
    cell4_src = "".join(code_cells[2]["source"])
    cell5_src = "".join(code_cells[3]["source"])
    cell5_prefix = cell5_src.split("pv_dev_csv = find_file_in_roots")[0]
    cell5_funcs_only = cell5_src.split("def load_pd_records(")[1].split("pd_dev_raw = ")[0]
    load_pd_src = "def load_pd_records(" + cell5_funcs_only

    ns = {"Path": Path, "Image": Image, "np": np, "pd": pd, "hashlib": __import__("hashlib"), "SEARCH_ROOTS": [tmp_path]}
    ns["TF"] = __import__("torchvision.transforms.functional", fromlist=["center_crop"])
    exec(compile(cell4_src, "cell4", "exec"), ns)  # noqa: S102
    exec(compile(cell5_prefix, "cell5_prefix", "exec"), ns)  # noqa: S102
    exec(compile(load_pd_src, "cell5_load_pd", "exec"), ns)  # noqa: S102

    assert ns["_clean_str"](float("nan")) == ""
    assert ns["_clean_str"](None) == ""
    assert ns["_clean_str"]("  abc  ") == "abc"

    img_root = tmp_path / "PlantDoc" / "train"
    (img_root / "Apple leaf").mkdir(parents=True)
    img_path = img_root / "Apple leaf" / "sample.jpg"
    Image.new("RGB", (32, 32), color=(30, 140, 50)).save(img_path)

    df = pd.DataFrame([{"relative_path": "Apple leaf/sample.jpg", "label": "Apple leaf", "sha256": float("nan")}])
    records = ns["load_pd_records"](df, img_root)
    assert len(records) == 1
    assert records[0]["sha256"] != "nan"
    assert len(records[0]["sha256"]) == 64

    # Verify safe_names.csv mapping resolves sanitized Kaggle PlantDoc filenames cleanly
    safe_root = tmp_path / "plant-doc" / "train"
    (safe_root / "Apple Scab Leaf").mkdir(parents=True)
    safe_img = safe_root / "Apple Scab Leaf" / "apple_20scab.jpg"
    Image.new("RGB", (32, 32), color=(40, 120, 60)).save(safe_img)
    ns["SAFE_NAMES_CSV"] = tmp_path / "plant-doc" / "safe_names.csv"
    ns["SAFE_NAMES_MAP"] = {"train/Apple Scab Leaf/apple%20scab.jpg": "train/Apple Scab Leaf/apple_20scab.jpg"}
    resolved_dir = ns["resolve_image_dir"](tmp_path / "plantdoc_train.csv", "PlantDoc", "train", ["Apple Scab Leaf/apple%20scab.jpg"])
    assert resolved_dir == safe_root
    safe_records = ns["load_pd_records"](
        pd.DataFrame([{"relative_path": "Apple Scab Leaf/apple%20scab.jpg", "label": "Apple Scab Leaf", "sha256": float("nan")}]),
        resolved_dir,
        split_name="train",
    )
    assert len(safe_records) == 1 and safe_records[0]["path"].endswith("apple_20scab.jpg")


def test_notebook_backbone_loader_and_weights_only_roundtrip(tmp_path: Path):
    mod = importlib.import_module("build_unified_extended_pretrain_notebook")
    nb = mod.build_notebook()
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]

    cell2_src = "".join(code_cells[0]["source"])
    safe_loader_src = "def load_checkpoint_safe(" + cell2_src.split("def load_checkpoint_safe(")[1].split("\nset_seed(")[0]
    cell7_src = "".join(code_cells[5]["source"])
    classes_only = cell7_src.split("\nraw_model = UnifiedGatedPlantCNN(")[0]

    ns = {
        "Path": Path,
        "torch": torch,
        "nn": torch.nn,
        "pickle": __import__("pickle"),
        "warnings": __import__("warnings"),
    }
    exec(compile(safe_loader_src, "cell2_safe_loader", "exec"), ns)  # noqa: S102
    exec(compile(classes_only, "cell7_arch", "exec"), ns)  # noqa: S102

    nb_model = ns["UnifiedGatedPlantCNN"](num_crops=14, num_diseases=38, init_gate_bias=2.0)

    # 1. Shape mismatch & norm./disease_head./crop_head. translation & bad layer_scale gamma validation
    bad_ckpt = tmp_path / "partial.pt"
    torch.save(
        {
            "model_state_dict": {
                "norm.weight": nb_model.head.norm.weight.detach().clone(),
                "norm.bias": nb_model.head.norm.bias.detach().clone(),
                "disease_head.weight": torch.zeros(10, 768),  # shape mismatch
                "crop_head.weight": nb_model.head.crop_head.weight.detach().clone(),
                "stages.0.0.pwconv2.weight": nb_model.stages[0][0].pwconv2.weight.detach().clone(),
                "stages.0.0.layer_scale": torch.ones(3),  # wrong gamma.shape[0]
            }
        },
        bad_ckpt,
    )
    stats = nb_model.load_pretrained_backbone(str(bad_ckpt))
    assert stats["matched"] == 4
    assert stats["folded_layer_scales"] == 0
    assert any("disease_head.weight" in k for k in stats["unexpected_keys"])
    assert "stages.0.0.layer_scale" in stats["unexpected_keys"]

    # 2. Empty-match guard raises RuntimeError
    empty_ckpt = tmp_path / "empty.pt"
    torch.save({"model_state_dict": {"unknown.weight": torch.zeros(2, 2)}}, empty_ckpt)
    with pytest.raises(RuntimeError, match="No compatible tensors matched"):
        nb_model.load_pretrained_backbone(str(empty_ckpt))

    # 3. Pure-builtin checkpoint round-trips with weights_only=True
    saved_path = tmp_path / "best.pt"
    clean_state = {str(k): v.detach().cpu() for k, v in nb_model.state_dict().items()}
    torch.save(
        {
            "model_state_dict": clean_state,
            "architecture": "unified_gated_cnn",
            "classes": ["a", "b"],
            "crops": ["c"],
            "image_size": int(224),
            "normalization_mean": [float(v) for v in (0.485, 0.456, 0.406)],
            "normalization_std": [float(v) for v in (0.229, 0.224, 0.225)],
            "manifest_sha256": str("abc"),
            "seed": int(42),
            "epoch": int(np.int64(1)),
            "val_score": float(np.float64(0.91)),
            "pd_val_joint_acc": float(np.float64(0.85)),
            "pv_val_joint_acc": float(np.float64(0.99)),
        },
        saved_path,
    )
    loaded = torch.load(saved_path, map_location="cpu", weights_only=True)
    assert loaded["epoch"] == 1
    assert loaded["val_score"] == pytest.approx(0.91)


def _install_gradio_stub_if_missing(monkeypatch):
    if importlib.util.find_spec("gradio") is not None:
        return

    class _DummyCtx:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def click(self, *args, **kwargs):
            pass

        def change(self, *args, **kwargs):
            pass

        def launch(self, *args, **kwargs):
            pass

    gr_stub = ModuleType("gradio")
    gr_stub.themes = SimpleNamespace(Soft=lambda **kwargs: object())
    for name in ("Blocks", "Markdown", "Row", "Column", "Image", "Button", "Examples", "Label", "Accordion"):
        setattr(gr_stub, name, _DummyCtx)
    monkeypatch.setitem(sys.modules, "gradio", gr_stub)


def test_app_and_hf_space_calibration_config_override(tmp_path: Path, repo: Path, monkeypatch):
    _install_gradio_stub_if_missing(monkeypatch)

    model = UnifiedGatedPlantCNN(num_crops=14, num_diseases=38)
    ckpt_path = tmp_path / "unified_gated_plant_cnn_extended_best.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    cfg_path = tmp_path / "calibration_config.json"
    cfg_payload = {
        "temperature": 1.85,
        "crop_temperature": 1.35,
        "q_hat": 0.9123,
        "energy_threshold": -6.25,
        "conformal_method": "thr",
    }
    cfg_path.write_text(json.dumps(cfg_payload), encoding="utf-8")

    # Prevent network downloads in resolve_checkpoint while keeping real huggingface_hub exports intact for gradio
    if importlib.util.find_spec("huggingface_hub") is not None:
        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kwargs: str(ckpt_path))
    else:
        hf_stub = ModuleType("huggingface_hub")
        hf_stub.hf_hub_download = lambda **kwargs: str(ckpt_path)
        monkeypatch.setitem(sys.modules, "huggingface_hub", hf_stub)

    spec = importlib.util.spec_from_file_location("_test_root_app", repo / "app.py")
    assert spec is not None and spec.loader is not None
    app_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app_mod)

    # Root app.load_engine must NOT override calibration_config.json with hardcoded q_hat/energy_threshold
    eng = app_mod.load_engine(checkpoint_path=ckpt_path, calibration_config_path=None)
    assert eng.temperature == pytest.approx(1.85)
    assert eng.crop_temperature == pytest.approx(1.35)
    assert eng.q_hat == pytest.approx(0.9123)
    assert eng.energy_threshold == pytest.approx(-6.25)
    assert eng.conformal_method == "thr"

    # HF Space wrapper must apply ALL calibration fields and support 3-tier priority lookup
    hf_spec = importlib.util.spec_from_file_location("_test_hf_space_app", repo / "deploy" / "hf_space" / "app.py")
    assert hf_spec is not None and hf_spec.loader is not None
    hf_mod = importlib.util.module_from_spec(hf_spec)
    hf_spec.loader.exec_module(hf_mod)

    space_dir = tmp_path / "space"
    fake_repo = tmp_path / "repo"
    reports_dir = fake_repo / "reports" / "unified_extended"
    space_dir.mkdir()
    reports_dir.mkdir(parents=True)

    monkeypatch.setattr(hf_mod, "FILE_DIR", space_dir)
    monkeypatch.setattr(hf_mod, "REPO_ROOT", fake_repo)

    # Priority 3: reports/unified_extended/calibration_config.json
    (reports_dir / "calibration_config.json").write_text(json.dumps(cfg_payload), encoding="utf-8")
    assert hf_mod.resolve_calibration_config_path() == reports_dir / "calibration_config.json"

    # Priority 2: REPO_ROOT/calibration_config.json overrides reports
    root_cfg = {**cfg_payload, "temperature": 2.1, "q_hat": 0.88, "conformal_method": "aps"}
    (fake_repo / "calibration_config.json").write_text(json.dumps(root_cfg), encoding="utf-8")
    assert hf_mod.resolve_calibration_config_path() == fake_repo / "calibration_config.json"

    # Priority 1: FILE_DIR/calibration_config.json overrides REPO_ROOT
    space_cfg = {
        "temperature": 2.4,
        "crop_temperature": 1.6,
        "q_hat": 0.935,
        "energy_threshold": -5.1,
        "conformal_method": "thr",
    }
    (space_dir / "calibration_config.json").write_text(json.dumps(space_cfg), encoding="utf-8")
    assert hf_mod.resolve_calibration_config_path() == space_dir / "calibration_config.json"

    hf_mod.apply_calibration_config(eng)
    assert eng.temperature == pytest.approx(2.4)
    assert eng.crop_temperature == pytest.approx(1.6)
    assert eng.q_hat == pytest.approx(0.935)
    assert eng.energy_threshold == pytest.approx(-5.1)
    assert eng.conformal_method == "thr"

    # Partial Space calibration_config.json MUST reset omitted fields to defaults (not keep root values)
    partial_space_cfg = {"temperature": 2.9}
    (space_dir / "calibration_config.json").write_text(json.dumps(partial_space_cfg), encoding="utf-8")
    hf_mod.apply_calibration_config(eng)
    assert eng.temperature == pytest.approx(2.9)
    assert eng.crop_temperature == pytest.approx(1.0)
    assert eng.q_hat == pytest.approx(0.9822)
    assert eng.energy_threshold == pytest.approx(-3.5)
    assert eng.conformal_method == "aps"

    # HF Space load_engine must use Space config independently and NOT mutate root app's ENGINE
    root_t_before = app_mod.ENGINE.temperature
    space_eng = hf_mod.load_engine(checkpoint_path=ckpt_path, calibration_config_path=None)
    assert space_eng is not app_mod.ENGINE
    assert space_eng.temperature == pytest.approx(2.9)
    assert space_eng.crop_temperature == pytest.approx(1.0)
    assert space_eng.q_hat == pytest.approx(0.9822)
    assert app_mod.ENGINE.temperature == pytest.approx(root_t_before)

    # Standalone Space deployment (FILE_DIR.name != "hf_space" and NO root app.py) must NOT recurse
    standalone_dir = tmp_path / "standalone_space"
    standalone_dir.mkdir()
    standalone_app = standalone_dir / "app.py"
    standalone_app.write_text((repo / "deploy" / "hf_space" / "app.py").read_text(encoding="utf-8"), encoding="utf-8")
    (standalone_dir / "calibration_config.json").write_text(json.dumps({"temperature": 1.42}), encoding="utf-8")

    monkeypatch.chdir(standalone_dir)
    st_spec = importlib.util.spec_from_file_location("_test_standalone_hf_space", standalone_app)
    assert st_spec is not None and st_spec.loader is not None
    st_mod = importlib.util.module_from_spec(st_spec)
    st_spec.loader.exec_module(st_mod)
    assert st_mod.REPO_ROOT == standalone_dir
    assert st_mod.ENGINE.temperature == pytest.approx(1.42)
    assert st_mod.ENGINE.conformal_method == "aps"


def test_notebook_cifar100_oe_disjoint_ood_suites_and_worker_seeding():
    import random

    mod = importlib.import_module("build_unified_extended_pretrain_notebook")
    nb = mod.build_notebook()
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]

    cell2_src = "".join(code_cells[0]["source"])
    cell4_src = "".join(code_cells[2]["source"])
    cell6_src = "".join(code_cells[4]["source"])
    cell10_src = "".join(code_cells[8]["source"])

    # 1. Verify WeightedRandomSampler generator and DataLoader worker_init_fn are configured
    assert "WeightedRandomSampler(" in cell6_src
    assert "generator=sampler_generator" in cell6_src
    assert "worker_init_fn=seed_worker" in cell6_src
    assert "generator=loader_generator" in cell6_src

    # 2. Verify CIFAR-100 85-class OE filtering (not CIFAR-10) and per-suite OOD reporting
    assert "torchvision.datasets.CIFAR100(" in cell6_src
    assert "CIFAR100_FLORA_EXCLUDE" in cell6_src
    assert "ood_suite_names" in cell10_src
    assert "ood_suites_vs_pd_test" in cell10_src
    assert "ood_suites_vs_pv_test" in cell10_src
    assert "ood_test_d_logits" not in cell10_src

    # 3. Compile & test helper functions from Cell 6 and score_ood_suite from Cell 10
    cell6_helpers = cell6_src.split("def seed_worker(")[1].split("sampler_generator = ")[0]
    cell6_oe_helpers = cell6_src.split("MEAN_T = ")[1].split("cifar100_oe_uint8 = ")[0]
    cell6_sample_oe = "oe_train_rng = " + cell6_src.split("oe_train_rng = ")[1]
    cell10_score_fn = "def score_ood_suite(" + cell10_src.split("def score_ood_suite(")[1].split("\nood_vs_pd_test = ")[0]

    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    import math
    import torchvision.transforms.functional as TF
    import torch.nn.functional as F
    from torch.utils.data import Dataset

    ns = {
        "torch": torch,
        "F": F,
        "TF": TF,
        "Dataset": Dataset,
        "Image": Image,
        "np": np,
        "random": random,
        "math": math,
        "SEED": 42,
        "roc_auc_score": roc_auc_score,
        "average_precision_score": average_precision_score,
        "roc_curve": roc_curve,
    }
    exec(compile(cell4_src, "cell4_tax", "exec"), ns)  # noqa: S102
    exec(compile("def seed_worker(" + cell6_helpers, "cell6_seed", "exec"), ns)  # noqa: S102
    exec(compile("MEAN_T = " + cell6_oe_helpers, "cell6_oe", "exec"), ns)  # noqa: S102
    raw_e_src = "def raw_energy(" + "".join(code_cells[7]["source"]).split("def raw_energy(")[1].split("\ndef score_predictions(")[0]
    exec(compile(raw_e_src, "cell9_energy", "exec"), ns)  # noqa: S102
    exec(compile(cell10_score_fn, "cell10_ood_score", "exec"), ns)  # noqa: S102

    assert "SEED =" in cell2_src
    assert len(ns["CIFAR100_FLORA_EXCLUDE"]) == 15

    # Verify CIFAR-100 85-class filter + sample_oe_batch with synthetic 100-class dataset
    flora_list = sorted(ns["CIFAR100_FLORA_EXCLUDE"])
    mock_classes = flora_list + [f"nonplant_{i}" for i in range(85)]
    assert len(mock_classes) == 100
    excluded_ids = {i for i, name in enumerate(mock_classes) if name in ns["CIFAR100_FLORA_EXCLUDE"]}
    oe_cls_ids = {i for i in range(len(mock_classes)) if i not in excluded_ids}
    assert len(excluded_ids) == 15
    assert len(oe_cls_ids) == 85

    ns["cifar100_oe_uint8"] = np.full((10, 32, 32, 3), 128, dtype=np.uint8)
    exec(compile(cell6_sample_oe, "cell6_sample_oe", "exec"), ns)  # noqa: S102
    c100_batch = ns["sample_oe_batch"](5)
    assert c100_batch.shape == (5, 3, 224, 224) and torch.isfinite(c100_batch).all()

    # seed_worker produces distinct deterministic RNG state per worker
    torch.manual_seed(12345)
    ns["seed_worker"](0)
    r_a, np_a = random.random(), float(np.random.random())  # noqa: S311
    torch.manual_seed(12346)
    ns["seed_worker"](1)
    r_b, np_b = random.random(), float(np.random.random())  # noqa: S311
    assert (r_a, np_a) != (r_b, np_b)

    # Synthetic OE fallback vs disjoint noise vs disjoint Fourier textures + Uint8ResizeDataset
    ns["cifar100_oe_uint8"] = None
    fallback_oe = ns["sample_oe_batch"](6)
    assert fallback_oe.shape == (6, 3, 224, 224) and torch.isfinite(fallback_oe).all()

    rng1 = np.random.default_rng(7)
    train_oe = ns["generate_train_synthetic_oe_batch"](6, rng1, size=64)
    noise_ood = ns["generate_disjoint_noise_ood"](6, np.random.default_rng(1999), size=64)
    tex_ood = ns["generate_disjoint_texture_ood"](4, np.random.default_rng(2027), size=64)
    assert train_oe.shape == (6, 3, 64, 64) and torch.isfinite(train_oe).all()
    assert noise_ood.shape == (6, 3, 64, 64) and torch.isfinite(noise_ood).all()
    assert tex_ood.shape == (4, 3, 64, 64) and torch.isfinite(tex_ood).all()

    ds_u8 = ns["Uint8ResizeDataset"](np.zeros((3, 32, 32, 3), dtype=np.uint8))
    assert len(ds_u8) == 3
    assert ds_u8[0].shape == (3, 224, 224)

    # Per-suite OOD scoring
    id_logits = np.full((20, 38), 0.0, dtype=np.float32)
    id_logits[:, 0] = 9.0
    ood_logits = np.zeros((15, 38), dtype=np.float32)
    metrics = ns["score_ood_suite"](id_logits, ood_logits, tau_e=-6.0)
    assert metrics["auroc"] == pytest.approx(1.0)
    assert metrics["aupr_ood"] == pytest.approx(1.0)
    assert metrics["fpr95"] == pytest.approx(0.0)
    assert metrics["n_id"] == 20
    assert metrics["n_ood"] == 15


def test_pyproject_has_no_stale_per_file_ignore_for_unified_gated_tests(repo: Path):
    import tomllib

    data = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
    ignores = data["tool"]["ruff"]["lint"]["per-file-ignores"]
    assert "tests/test_unified_gated_cnn.py" not in ignores


def test_pyproject_declares_taxonomy_bundle_package_data(repo: Path):
    import tomllib

    data = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_data = data["tool"]["setuptools"]["package-data"]
    assert "taxonomy_bundle.json" in pkg_data["plant_disease"]
    assert (repo / "src" / "plant_disease" / "taxonomy_bundle.json").is_file()
