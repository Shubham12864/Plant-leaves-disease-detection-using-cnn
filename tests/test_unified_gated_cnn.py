"""Unit tests for the Unified Gated Plant CNN architecture."""
import pytest
import torch

try:
    from plant_disease.models import build_model
    from plant_disease.models.unified_gated_cnn import (
        SpatialSaliencyGating,
        HierarchicalConditionedHead,
        UnifiedGatedPlantCNN,
    )
except ImportError:
    from src.plant_disease.models import build_model
    from src.plant_disease.models.unified_gated_cnn import (
        SpatialSaliencyGating,
        HierarchicalConditionedHead,
        UnifiedGatedPlantCNN,
    )


def test_spatial_saliency_gating():
    in_channels = 384
    alpha = 0.1
    gating = SpatialSaliencyGating(in_channels=in_channels, alpha=alpha)
    x = torch.randn(2, in_channels, 14, 14)
    gated, mask = gating(x)

    assert gated.shape == x.shape
    assert mask.shape == (2, 1, 14, 14)
    assert (mask >= 0.0).all() and (mask <= 1.0).all()
    # Check attenuation scaling: gain in [alpha, 1.0] for non-negative activations
    relu_x = torch.relu(x)
    gated_relu, _ = gating(relu_x)
    assert (gated_relu <= relu_x + 1e-5).all()
    assert (gated_relu >= alpha * relu_x - 1e-5).all()


def test_hierarchical_conditioned_head():
    in_features = 768
    num_crops = 14
    num_diseases = 38
    head = HierarchicalConditionedHead(
        in_features=in_features, num_crops=num_crops, num_diseases=num_diseases
    )
    feat = torch.randn(4, in_features)
    disease_logits, crop_logits = head(feat)

    assert disease_logits.shape == (4, num_diseases)
    assert crop_logits.shape == (4, num_crops)


def test_unified_gated_plant_cnn_forward():
    model = UnifiedGatedPlantCNN(num_crops=14, num_diseases=38)
    x = torch.randn(2, 3, 224, 224)
    # Default return_mask=True
    disease_logits, crop_logits, mask = model(x)

    assert disease_logits.shape == (2, 38)
    assert crop_logits.shape == (2, 14)
    # Mask spatial dimensions should be H/16, W/16 = 14x14
    assert mask.shape == (2, 1, 14, 14)

    # Test return_mask=False
    out = model(x, return_mask=False)
    assert len(out) == 2
    assert out[0].shape == (2, 38)
    assert out[1].shape == (2, 14)


def test_unified_gated_plant_cnn_backward_gradients():
    model = UnifiedGatedPlantCNN(num_crops=14, num_diseases=38)
    x = torch.randn(2, 3, 224, 224, requires_grad=True)
    disease_logits, crop_logits, mask = model(x)

    loss = disease_logits.sum() + 0.3 * crop_logits.sum() + 0.1 * mask.sum()
    loss.backward()

    # Verify gradients flow into the gating module
    assert model.saliency_gating.conv1.weight.grad is not None
    assert model.saliency_gating.conv2.weight.grad is not None
    assert x.grad is not None


def test_energy_computation():
    model = UnifiedGatedPlantCNN(num_crops=14, num_diseases=38)
    logits = torch.randn(3, 38)
    energy = model.compute_energy(logits, temperature=1.0)

    assert energy.shape == (3,)
    # Free energy: -T * logsumexp(logits / T)
    expected = -1.0 * torch.logsumexp(logits, dim=-1)
    assert torch.allclose(energy, expected)


def test_build_model_integration():
    m = build_model("unified_gated_cnn", num_classes=38)
    assert isinstance(m, UnifiedGatedPlantCNN)
    assert m.num_diseases == 38
    assert m.num_crops == 14


def test_load_pretrained_folds_layer_scale(tmp_path):
    """Verify torchvision ConvNeXt-Tiny transfer folds layer_scale into pwconv2 and transfers heads."""
    import torchvision.models as tv_models

    tv_model = tv_models.convnext_tiny(num_classes=38)
    with torch.no_grad():
        # Set distinct non-zero layer_scale and head weights to verify folding
        tv_model.features[1][0].layer_scale.fill_(0.25)
        tv_model.features[1][0].block[5].weight.fill_(2.0)
        tv_model.features[1][0].block[5].bias.fill_(4.0)
        tv_model.classifier[2].weight.fill_(0.5)

    ckpt_path = tmp_path / "convnext_tiny_mock.pt"
    torch.save({"model_state_dict": tv_model.state_dict()}, ckpt_path)

    gated = UnifiedGatedPlantCNN(num_crops=14, num_diseases=38)
    stats = gated.load_pretrained_backbone(str(ckpt_path))

    assert stats["folded_layer_scales"] == 18
    assert stats["unexpected"] == 0
    assert stats["matched"] > 0
    assert stats["missing"] > 0
    assert torch.allclose(gated.stages[0][0].pwconv2.weight, torch.full_like(gated.stages[0][0].pwconv2.weight, 0.5))
    assert torch.allclose(gated.stages[0][0].pwconv2.bias, torch.full_like(gated.stages[0][0].pwconv2.bias, 1.0))
    assert torch.allclose(gated.head.disease_head.weight, torch.full_like(gated.head.disease_head.weight, 0.5))


def test_init_gate_bias_preserved_after_init_weights():
    model = UnifiedGatedPlantCNN(num_crops=14, num_diseases=38, init_gate_bias=2.0)
    assert model.saliency_gating.conv2.bias is not None
    assert torch.allclose(model.saliency_gating.conv2.bias, torch.tensor([2.0]))
    x = torch.zeros(1, 384, 14, 14)
    _, mask = model.saliency_gating(x)
    # With zero input and zero-mean GroupNorm, gate output reflects sigmoid(2.0) ~ 0.8808
    assert 0.80 < float(mask.mean().item()) < 0.95


def test_taxonomy_and_pathogen_advisories():
    import csv
    from pathlib import Path
    from PIL import Image

    try:
        from plant_disease.taxonomy import (
            CLASSES_38,
            CROPS_14,
            CLASS_TO_CROP_IDX,
            CROP_TO_BOTANICAL_FAMILY,
            DISEASE_PROFILES_38,
            PLANTDOC_TO_PV_MAP,
            get_disease_profile,
            get_treatment_for_disease,
            preprocess_pil_image,
        )
    except ImportError:
        from src.plant_disease.taxonomy import (
            CLASSES_38,
            CROPS_14,
            CLASS_TO_CROP_IDX,
            CROP_TO_BOTANICAL_FAMILY,
            DISEASE_PROFILES_38,
            PLANTDOC_TO_PV_MAP,
            get_disease_profile,
            get_treatment_for_disease,
            preprocess_pil_image,
        )

    assert len(CLASSES_38) == 38
    assert len(CROPS_14) == 14
    assert len(CLASS_TO_CROP_IDX) == 38
    assert set(DISEASE_PROFILES_38.keys()) == set(CLASSES_38)

    # Every class has complete pathogen-accurate fields and matching botanical family
    required_keys = {
        "display_name",
        "crop",
        "botanical_family",
        "pathogen",
        "kingdom_group",
        "frac_irac_code",
        "target_site",
        "organic",
        "chemical",
        "cultural",
        "regulatory_note",
    }
    for code in CLASSES_38:
        prof = get_disease_profile(code)
        assert required_keys <= set(prof.keys()), code
        assert prof["botanical_family"] == CROP_TO_BOTANICAL_FAMILY[code.split("___")[0]]

    # Specific agronomic correctness assertions
    corn_nclb = get_disease_profile("Corn_(maize)___Northern_Leaf_Blight")
    assert "oomycete" in corn_nclb["chemical"].lower() or "do not use oomycete" in corn_nclb["chemical"].lower()
    assert "solanaceous" not in corn_nclb["cultural"].lower()

    grape_blight = get_disease_profile("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)")
    assert "do not prescribe annual crop rotation" in grape_blight["chemical"].lower()
    assert "solanaceous" not in grape_blight["cultural"].lower()

    tomv = get_disease_profile("Tomato___Tomato_mosaic_virus")
    assert "insecticides are ineffective" in tomv["chemical"].lower()
    assert "vector sprays are unnecessary" in tomv["organic"].lower()

    for lb in ("Potato___Late_blight", "Tomato___Late_blight"):
        lb_prof = get_disease_profile(lb)
        assert "frac 40" in lb_prof["frac_irac_code"].lower()
        assert "frac 21" in lb_prof["frac_irac_code"].lower()
        assert "oomycete" in lb_prof["kingdom_group"].lower()

    virus_adv = get_treatment_for_disease("Tomato___Tomato_Yellow_Leaf_Curl_Virus")
    assert "fungicides are ineffective" in virus_adv["chemical"].lower()

    mite_adv = get_treatment_for_disease("Tomato___Spider_mites Two-spotted_spider_mite")
    assert "miticide" in mite_adv["chemical"].lower()

    # Exact 28-key PlantDoc map parity with data/manifests/plantdoc_to_plantvillage_map.csv
    map_csv = Path(__file__).resolve().parents[1] / "data" / "manifests" / "plantdoc_to_plantvillage_map.csv"
    with map_csv.open(encoding="utf-8") as handle:
        csv_map = {row["plantdoc_label"]: row["plantvillage_label"] for row in csv.DictReader(handle)}
    assert len(PLANTDOC_TO_PV_MAP) == 28
    assert PLANTDOC_TO_PV_MAP == csv_map
    assert "Potato leaf" not in PLANTDOC_TO_PV_MAP
    assert PLANTDOC_TO_PV_MAP["Tomato two spotted spider mites leaf"] == "Tomato___Spider_mites Two-spotted_spider_mite"

    # Non-square photo preprocessing produces exact 224x224 center crop
    wide_img = Image.new("RGB", (640, 360), color=(20, 120, 40))
    cropped = preprocess_pil_image(wide_img, target_size=224, center_crop=True)
    assert cropped.size == (224, 224)


def test_diagnostic_engine_outputs_and_calibration_config(tmp_path):
    import json
    from PIL import Image

    try:
        from plant_disease.diagnostic_engine import PlantDiagnosticEngine
    except ImportError:
        from src.plant_disease.diagnostic_engine import PlantDiagnosticEngine

    model = UnifiedGatedPlantCNN(num_crops=14, num_diseases=38)
    ckpt_path = tmp_path / "dummy_unified.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    cfg_path = tmp_path / "calibration_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "temperature": 1.75,
                "crop_temperature": 1.25,
                "q_hat": 0.9999,
                "energy_threshold": -100.0,
                "conformal_method": "aps",
            }
        ),
        encoding="utf-8",
    )

    engine = PlantDiagnosticEngine(checkpoint_path=ckpt_path, calibration_config_path=cfg_path)
    assert engine.temperature == pytest.approx(1.75)
    assert engine.crop_temperature == pytest.approx(1.25)
    assert engine.q_hat == pytest.approx(0.9999)
    assert engine.energy_threshold == pytest.approx(-100.0)

    img = Image.new("RGB", (400, 300), color=(40, 100, 30))
    res = engine.diagnose_image(img)

    assert res["saliency_mask"].shape == (224, 224)
    assert 1 <= res["conformal_set_size"] <= 38
    assert len(res["conformal_all_classes"]) == res["conformal_set_size"]
    assert len(res["conformal_prediction_set"]) <= 8
    assert res["conformal_truncated"] is (res["conformal_set_size"] > 8)
    assert res["is_foliar_leaf"] is False  # energy > -100.0
    assert res["high_uncertainty_abstain"] is True
    assert res["crop_botanical_family"]
    assert "pathogen" in res["disease_profile"]
    assert "organic" in res["treatment_advisory"]
    assert len(res["top3_candidates"]) == 3
    assert res["inference_ms"] >= 0.0

    # Verify explicit constructor args override config AND energy is invariant to temperature scaling
    engine_override = PlantDiagnosticEngine(
        checkpoint_path=ckpt_path,
        calibration_config_path=cfg_path,
        temperature=3.0,
        q_hat=0.5,
        energy_threshold=100.0,
    )
    res_override = engine_override.diagnose_image(img)
    assert engine_override.temperature == pytest.approx(3.0)
    assert res_override["free_energy"] == pytest.approx(res["free_energy"], abs=1e-5)
    assert res_override["is_foliar_leaf"] is True


def test_no_hardcoded_secrets_in_src_or_scripts():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    secret_pattern = re.compile(r"(KGAT_[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{20,})")
    for folder in ("src", "scripts"):
        for path in (root / folder).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".sh", ".ps1"}:
                text = path.read_text(encoding="utf-8", errors="ignore")
                match = secret_pattern.search(text)
                assert match is None, f"Potential hardcoded secret found in {path}: {match.group(0)[:8]}..."


def test_taxonomic_and_energy_margin_losses():
    try:
        from plant_disease.losses import EnergyMarginLoss, TaxonomicConsistencyLoss
        from plant_disease.taxonomy import CLASS_TO_CROP_IDX, CROPS_14
    except ImportError:
        from src.plant_disease.losses import EnergyMarginLoss, TaxonomicConsistencyLoss
        from src.plant_disease.taxonomy import CLASS_TO_CROP_IDX, CROPS_14

    tax_loss_fn = TaxonomicConsistencyLoss(CLASS_TO_CROP_IDX, len(CROPS_14))
    d_logits = torch.randn(4, 38, requires_grad=True)
    c_logits = torch.randn(4, 14, requires_grad=True)
    l_tax = tax_loss_fn(d_logits, c_logits)
    assert l_tax.item() >= 0.0
    l_tax.backward()
    assert d_logits.grad is not None and c_logits.grad is not None

    eng_loss_fn = EnergyMarginLoss(m_in=-7.0, m_out=-2.0)
    id_logits = torch.full((4, 38), 2.0)  # low energy (~ -5.6 -> some penalty vs -7)
    ood_logits = torch.zeros(4, 38)  # high energy (~ -3.6 -> < -2 -> penalty)
    l_eng = eng_loss_fn(id_logits, ood_logits)
    assert l_eng.item() > 0.0
