import pandas as pd
import pytest

from src import paths
from src.config import BACKBONES, OUTER_FOLDS
from src.eval import predict


def test_predict_requires_operating_points(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "operating_points_json", lambda backbone, outer: tmp_path / "tidak_ada.json")
    with pytest.raises(SystemExit):
        predict.require_operating_points("dinov2_vitb14", 0)


def test_predict_rejects_unknown_backbone():
    with pytest.raises(SystemExit):
        predict.require_test_allowed("bukan_backbone")


def test_operating_point_before_test():
    """Nilai operasional dan konfigurasi terpilih tiap outer fold ditulis sebelum prediksi test (berkas sungguhan)."""
    checked = 0
    for b in BACKBONES:
        preds = list(paths.predictions_dir(b, "test").glob("*.parquet"))
        if not preds:
            continue
        first = min(p.stat().st_mtime for p in preds)
        prop = pd.read_parquet(paths.predictions_file(b, "test", "proposed"))
        if "outer" not in prop:
            pytest.skip("prediksi test masih rancangan holdout lama; arsipkan dengan tools/archive_round.py")
        outers = set(prop["outer"])
        assert outers == set(OUTER_FOLDS), f"prediksi test {b} tidak mencakup seluruh outer fold"
        for o in OUTER_FOLDS:
            for path in (paths.operating_points_json(b, o), paths.selection_json(b, o)):
                assert path.exists(), f"prediksi test {b} ada tanpa {path}"
                assert path.stat().st_mtime < first, f"{path} ditulis setelah prediksi test"
        checked += 1
    if checked == 0:
        pytest.skip("belum ada prediksi test")
