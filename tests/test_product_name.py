"""Raw product folder names (<name>4b / <name>8b) are configurable per city:
detection, explicit choice, and how the composite and registration scripts
use them."""

import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import register_to_solstice_composites as batch  # noqa: E402
from psnorm import compositing  # noqa: E402

FOUR = "_3B_AnalyticMS_SR_harmonized_clip.tif"
EIGHT = "_3B_AnalyticMS_SR_8b_harmonized_clip.tif"
UDM2 = "_3B_udm2_clip.tif"


def make_scene(raw, folder, period, scene_id, suffix):
    d = raw / folder / f"{folder}_{period}"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{scene_id}{suffix}").write_bytes(b"")
    (d / f"{scene_id}{UDM2}").write_bytes(b"")


def test_detects_the_product_name_from_the_raw_folders(tmp_path):
    (tmp_path / "boston4b").mkdir()
    (tmp_path / "boston8b").mkdir()
    (tmp_path / "orders").mkdir()
    (tmp_path / "scenes_boston4b.csv").write_text("")
    assert compositing.detect_product_name(str(tmp_path)) == "boston"


def test_detects_a_city_with_only_one_product(tmp_path):
    (tmp_path / "baltimore4b").mkdir()
    assert compositing.resolve_product_name(str(tmp_path), None, log=lambda *_: None) == "baltimore"


def test_several_or_no_product_names_need_an_explicit_choice(tmp_path):
    with pytest.raises(ValueError, match="no <name>4b"):
        compositing.detect_product_name(str(tmp_path))
    (tmp_path / "boston4b").mkdir()
    (tmp_path / "newyork8b").mkdir()
    with pytest.raises(ValueError, match="several product names"):
        compositing.detect_product_name(str(tmp_path))
    assert compositing.resolve_product_name(str(tmp_path), "newyork") == "newyork"


def test_a_wrong_product_name_fails_instead_of_finding_no_scenes(tmp_path):
    (tmp_path / "boston4b").mkdir()
    with pytest.raises(ValueError, match="check --product-name"):
        compositing.resolve_product_name(str(tmp_path), "philadelphia")


def test_discovers_scenes_under_any_product_name(tmp_path):
    make_scene(tmp_path, "boston4b", "2021_152_181", "20210601_150000_00_1234", FOUR)
    make_scene(tmp_path, "boston8b", "2022_152_181", "20220601_150000_00_2345", EIGHT)
    log = []
    four = compositing.discover_product_scenes(str(tmp_path), "boston4b", FOUR, UDM2, log=log.append)
    eight = compositing.discover_product_scenes(str(tmp_path), "boston8b", EIGHT, UDM2, log=log.append)
    assert [s.scene_id for s in four] == ["20210601_150000_00_1234"]
    assert [s.scene_id for s in eight] == ["20220601_150000_00_2345"]
    assert compositing.discover_product_scenes(str(tmp_path), "boston_missing8b", EIGHT, UDM2,
                                               log=log.append) == []
    assert "folder not found" in log[-1]


def test_registration_products_follow_the_product_name(tmp_path):
    (tmp_path / "boston4b").mkdir()
    (tmp_path / "boston8b").mkdir()
    raw = str(tmp_path)
    assert batch.product_list(raw, None, None) == ["boston4b", "boston8b"]
    assert batch.product_list(raw, "boston", "8b") == ["boston8b"]
    assert batch.product_list(raw, None, "boston4b") == ["boston4b"]
    assert batch.product_suffix("boston4b") == FOUR and batch.product_suffix("boston8b") == EIGHT
    with pytest.raises(ValueError):
        batch.product_list(raw, None, "boston")


def test_registration_tasks_use_the_city_folder_names(tmp_path, monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    raw = tmp_path / "raw"
    make_scene(raw, "boston8b", "2022_152_181", "20220601_150000_00_2345", EIGHT)
    monkeypatch.setattr(batch.io, "get_raster_info", lambda p: SimpleNamespace(width=4, height=5, band_count=8))
    composites = [(2022, datetime(2022, 6, 21), "solstice_2022.tif")]
    tasks = batch.build_tasks(str(raw), str(tmp_path / "out"), composites,
                              batch.product_list(str(raw), None, None))
    assert len(tasks) == 1
    assert tasks[0]["product"] == "boston8b"
    assert tasks[0]["output_relpath"] == os.path.join(
        "boston8b", "boston8b_2022_152_181", f"20220601_150000_00_2345{EIGHT}")
