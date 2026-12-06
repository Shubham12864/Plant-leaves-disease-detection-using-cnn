import pytest
import torch

from plant_disease.checkpoint_io import load_checkpoint
from plant_disease.diagnostic_engine import PlantDiagnosticEngine
from plant_disease.models.unified_gated_cnn import UnifiedGatedPlantCNN


def test_round_trips_a_plain_state_dict(tmp_path):
    path = tmp_path / "plain.pt"
    state = {"classes": ["a", "b"], "model_state_dict": {"w": torch.arange(4.0)}}
    torch.save(state, path)
    loaded = load_checkpoint(path)
    assert loaded["classes"] == ["a", "b"]
    assert torch.equal(loaded["model_state_dict"]["w"], torch.arange(4.0))


class _Custom:
    def __init__(self):
        self.value = 7


def test_falls_back_when_safe_load_refuses(tmp_path, capsys):
    path = tmp_path / "custom.pt"
    torch.save({"obj": _Custom()}, path)
    with pytest.warns(RuntimeWarning, match="compatibility mode"):
        loaded = load_checkpoint(path)
    assert loaded["obj"].value == 7
    assert "compatibility mode" in capsys.readouterr().out


def test_missing_checkpoint_raises_without_fallback(tmp_path):
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(FileNotFoundError):
        load_checkpoint(missing)


def test_engine_and_backbone_route_through_load_checkpoint(tmp_path):
    model = UnifiedGatedPlantCNN(num_crops=14, num_diseases=38)
    ckpt_path = tmp_path / "compat_unified.pt"
    torch.save({"model_state_dict": model.state_dict(), "meta": _Custom()}, ckpt_path)

    with pytest.warns(RuntimeWarning, match="compatibility mode"):
        engine = PlantDiagnosticEngine(checkpoint_path=ckpt_path)
    assert engine.checkpoint_path == ckpt_path

    fresh = UnifiedGatedPlantCNN(num_crops=14, num_diseases=38)
    with pytest.warns(RuntimeWarning, match="compatibility mode"):
        stats = fresh.load_pretrained_backbone(str(ckpt_path))
    assert stats["matched"] > 0
    assert stats["unexpected"] == 0
