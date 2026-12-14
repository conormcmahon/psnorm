"""scripts/run_composite_swap_normalization.py: re-normalizing one
composite group's scenes against another year's composite."""

import csv
import json
import os
import sys

import numpy as np
import pytest
from osgeo import gdal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)
import run_composite_swap_normalization as swap  # noqa: E402
from _raster_utils import write_geotiff  # noqa: E402
from test_pipeline import _write_varying_scene  # noqa: E402

from psnorm import model_io  # noqa: E402


def test_parse_swaps():
    assert swap.parse_swaps(["2023=2024", "2021=2022,2019=2020"]) == [(2023, 2024), (2021, 2022), (2019, 2020)]
    assert swap.parse_swaps(["2023=2024,2022=2024"]) == [(2023, 2024), (2022, 2024)]   # a shared reference
    for bad in (["2023"], ["2023=x"], ["2023=2024", "2023=2022"], ["2023=2023"]):
        with pytest.raises(ValueError):
            swap.parse_swaps(bad)


def _composite(path, ref, scale):
    bands, names = [], []
    for name in ["blue", "green", "red", "nir"]:
        for stat in ("median", "mean"):
            bands.append((ref[name] * scale).astype(np.float32))
            names.append(f"{name}_{stat}")
    return write_geotiff(path, bands, band_descriptions=names, nodata=-9999.0, dtype=gdal.GDT_Float32)


def test_swap_normalizes_a_groups_scenes_against_the_other_composite(tmp_path, monkeypatch, capsys):
    size = 60
    rng = np.random.default_rng(3)
    ref = {b: rng.uniform(lo, hi, (size, size)) for b, (lo, hi) in
           {"blue": (200, 3000), "green": (100, 1500), "red": (150, 2000), "nir": (300, 3500)}.items()}
    composites = tmp_path / "composites"
    composites.mkdir()
    _composite(str(composites / "solstice_2019.tif"), ref, 1.0)
    _composite(str(composites / "solstice_2020.tif"), ref, 1.2)
    raw = tmp_path / "raw"
    raw.mkdir()
    noise = np.random.default_rng(1)
    arrays = [np.clip(ref[b] / 1.1 + noise.normal(0, 30, (size, size)), 1, None).astype(np.uint16)
              for b in ("blue", "green", "red", "nir")]
    _write_varying_scene(raw, "20190601_120000_a", arrays)
    _write_varying_scene(raw, "20190602_120000_b", [a + 5 for a in arrays])
    _write_varying_scene(raw, "20200601_120000_c", arrays)
    norm = tmp_path / "norm"
    norm.mkdir()
    with open(norm / "composite_assignment.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene_id", "composite"])
        w.writerows([["20190601_120000_a", "solstice_2019"], ["20190602_120000_b", "solstice_2019"],
                     ["20200601_120000_c", "solstice_2020"]])

    monkeypatch.setattr(sys, "argv", [
        "run_composite_swap_normalization.py", "--input", str(raw), "--composite-dir", str(composites),
        "--normalization-dir", str(norm), "--swap", "2019=2020", "--composite-cache-dir", str(tmp_path / "cache"),
        "--no-omnicloudmask", "--device", "cpu", "--workers", "none", "--min-fit-pixels", "2",
        "--invariance-frequency-threshold", "0.1",
    ])
    swap.main()
    out = norm / "solstice_2019_vs_2020"
    models = sorted(os.listdir(out / "models"))
    assert models == ["20190601_120000_a_model.json", "20190602_120000_b_model.json"]  # only the 2019 group
    model = model_io.load_model(str(out / "models" / models[0]))
    assert model.reference_id.startswith("solstice_2020")
    assert not (out / "normalized").exists()
    manifest = json.loads((norm / swap.MANIFEST_NAME).read_text())
    assert manifest["solstice_2019_vs_2020"]["n_scenes"] == 2 and "error" not in manifest["solstice_2019_vs_2020"]
    assert "--group-dir solstice_2019=solstice_2019_vs_2020" in capsys.readouterr().out
