"""scripts/compare_composite_years.py and scripts/validate_reflectance_dataset.py."""

import csv
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import pyarrow.parquet as pq
from osgeo import gdal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import compare_composite_years as ccy  # noqa: E402
import validate_reflectance_dataset as vrd  # noqa: E402

gdal.UseExceptions()


def _write(path, arrays, names=None, dtype=gdal.GDT_Float32, nodata=None):
    h, w = arrays[0].shape
    ds = gdal.GetDriverByName("GTiff").Create(str(path), w, h, len(arrays), dtype)
    ds.SetGeoTransform((500000, 3, 0, 4400000, 0, -3))
    for i, a in enumerate(arrays, start=1):
        band = ds.GetRasterBand(i)
        band.WriteArray(a)
        if names:
            band.SetDescription(names[i - 1])
        if nodata is not None:
            band.SetNoDataValue(nodata)
    ds = None


def test_compare_composite_years(tmp_path):
    rng = np.random.default_rng(0)
    h, w = 300, 40                          # more rows than one strip
    ground = {"red": rng.uniform(500, 3000, (h, w)), "nir": rng.uniform(2000, 5000, (h, w))}
    norm, comp = tmp_path / "norm", tmp_path / "comp"
    comp.mkdir()
    mask = np.zeros((h, w), np.uint8)
    mask[::3, ::2] = 1
    for year in (2021, 2022, 2023, 2024):
        os.makedirs(norm / f"solstice_{year}" / "consensus")
        _write(norm / f"solstice_{year}" / "consensus" / "consensus_mask.tif", [mask], dtype=gdal.GDT_Byte)
        hazy = year == 2023
        arrays, names = [], []
        for band, g in ground.items():
            v = g * (0.6 if hazy else 1) + (800 if hazy else 0) + rng.normal(0, 400 if hazy else 20, g.shape)
            v[0, 0] = -9999
            arrays += [v - 100, v]          # a _min band, ignored, and the _median one
            names += [f"{band}_min", f"{band}_median"]
        _write(comp / f"solstice_{year}.tif", arrays, names, nodata=-9999)
    os.makedirs(norm / "solstice_2023_vs_2024" / "consensus")      # swap folders are not years
    out = tmp_path / "cmp.csv"
    ccy.main(["--normalization-dir", str(norm), "--composite-dir", str(comp), "--output", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert [(r["year_a"], r["year_b"], r["band"]) for r in rows] == [
        (a, b, band) for a, b in (("2021", "2022"), ("2022", "2023"), ("2023", "2024")) for band in ("red", "nir")]
    r2 = {(r["year_a"], r["band"]): float(r["r2"]) for r in rows}
    assert r2[("2021", "red")] > 0.99 and r2[("2022", "red")] < 0.9 and r2[("2023", "nir")] < 0.9
    assert all(int(r["n"]) == mask.sum() - 1 for r in rows)        # the nodata pixel is left out
    results = [{k: (int(v) if k in ("year_a", "year_b", "n") else v if k == "band" else float(v))
                for k, v in r.items()} for r in rows]
    flags = {s["year"]: ccy.flag_year(s, ccy.FLAG_LOG_SLOPE) for s in ccy.year_summary(results, [2021, 2022, 2023, 2024])}
    assert flags == {2021: "", 2022: "", 2023: "yes", 2024: "ambiguous"}   # 2024's only neighbour is 2023
    pytest.importorskip("matplotlib")
    for metric in ("slope", "bias", "rmse", "r2"):            # the heatmaps, next to the CSV
        png = tmp_path / f"cmp_{metric}.png"
        assert png.read_bytes()[:4] == b"\x89PNG"
    assert ccy.plot_paths("/x/composite_year_comparison.csv")["slope"] == "/x/composite_year_slope_comparison.png"


def test_find_gaps():
    d = dt.date
    gaps = vrd.find_gaps([d(2020, 1, 5), d(2020, 1, 10), d(2020, 1, 30)], d(2020, 1, 1), d(2020, 2, 10), 7)
    assert [(g["first_day"], g["last_day"], g["days"]) for g in gaps] == [
        (d(2020, 1, 11), d(2020, 1, 29), 19), (d(2020, 1, 31), d(2020, 2, 10), 11)]
    assert vrd.find_gaps([], d(2020, 1, 1), d(2020, 1, 3), 7) == []
    assert vrd.find_gaps([], d(2020, 1, 1), d(2020, 1, 9), 7)[0]["days"] == 9


def test_validate_reflectance_dataset(tmp_path):
    rows = []
    for tree, genus in ((1, "Acer"), (2, "Acer"), (3, "Quercus")):
        for k, day in enumerate((1, 3, 20)):
            ok = 0 if day == 3 else 1
            rows.append({"date": dt.date(2021, 6, day), "treeid": tree, "scene_id": f"s{day}",
                         "ndvi_original": 0.5, "ndvi_norm": 0.6, "red_norm_accepted": ok,
                         "red_reflectance_norm": 0.05, "nir_norm_accepted": 1, "nir_reflectance_norm": 0.4,
                         "genus": genus})
    df = pd.DataFrame(rows)
    data = tmp_path / "refl"
    for genus, g in df.groupby("genus"):
        os.makedirs(data / f"genus={genus}" / "tree_group=1")
        pq.write_table(pa.Table.from_pandas(g.drop(columns="genus"), preserve_index=False),
                       data / f"genus={genus}" / "tree_group=1" / "part-0.parquet")
    # s3's red fit fails on slope (as its norm_accepted 0 says); NIR passes everywhere
    sb = {"scene_id": [], "band": [], "selected_reflectance": [], "norm_slope": [], "norm_r2_all": [],
          "norm_ransac_inliers": [], "norm_identity_fallback": [], "norm_fallback_reason": []}
    for sid, source in (("s1", "affine"), ("s3", "original"), ("s20", "original")):
        for band in ("red", "nir"):
            for k, v in (("scene_id", sid), ("band", band), ("selected_reflectance", source),
                         ("norm_slope", 1.4 if (sid, band) == ("s3", "red") else 1.0), ("norm_r2_all", 0.95),
                         ("norm_ransac_inliers", 9000), ("norm_identity_fallback", 0), ("norm_fallback_reason", "")):
                sb[k].append(v)
    pq.write_table(pa.table(sb), tmp_path / "sb.parquet")
    out = tmp_path / "val"
    vrd.main(["--input", str(data), "--scene-bands", str(tmp_path / "sb.parquet"), "--output-dir", str(out),
              "--season-start", "06-02", "--season-end", "06-30"])
    report = open(out / "validation_report.md").read()
    assert "- Trees: 3" in report and "- Genera: 2" in report and "3.0 on average" in report
    assert "| **red and NIR** (normalized NDVI) | 9 | 66.7% | 66.7% |" in report
    assert "- affine: 33.3% of scenes" in report
    gaps = list(csv.DictReader(open(out / "ndvi_gaps.csv")))
    assert [(g["first_day"], g["last_day"], g["days"]) for g in gaps] == [("2021-06-02", "2021-06-19", "18")]
    season = list(csv.DictReader(open(out / "ndvi_gaps_growing_season.csv")))
    assert [(g["first_day"], g["last_day"], g["days"]) for g in season] == [
        ("2021-06-02", "2021-06-19", "18")]      # the season ends at the data's last date (06-20)
    per_year = list(csv.DictReader(open(out / "per_year.csv")))
    assert per_year[0]["scenes_per_tree"] == "3.0" and per_year[0]["trees_observed"] == "3"
    by_year = list(csv.DictReader(open(out / "rejection_reasons_red_nir_by_year.csv")))
    assert by_year == [{"year": "2021", "slope": "1", "accepted": "2"}]
    assert "differs from the dataset's norm_accepted: 0" in report
    reasons = pd.read_csv(out / "rejection_reasons.csv")
    for col in ("fraction_scenes", "fraction_observations"):    # fractions within each band sum to 1
        assert np.allclose(reasons.groupby("band")[col].sum(), 1.0)


def test_classify_reasons():
    import types
    sb = pd.DataFrame({
        "norm_slope": [None, 1.0, 1.0, 1.0, 1.3, 1.0, 1.0, 1.0, 1.0],
        "norm_r2_all": [None, 0.95, 0.95, None, 0.95, 0.5, 0.95, 0.95, 0.95],
        "norm_ransac_inliers": [None, 9000, 100, 9000, 9000, 9000, 100, 9000, 9000],
        "norm_identity_fallback": [None, 1, 1, 0, 0, 0, 0, 0, 1],
        "norm_fallback_reason": [None, "slope 1.6 outside plausible bounds", "only 12 consensus pixels", "", "",
                                 "", "", "", "something else"]})
    args = types.SimpleNamespace(min_slope=0.8, max_slope=1.25, min_norm_r2_all=0.9, min_ransac_inliers=5000)
    assert list(vrd.classify(sb, args)) == [
        "no fit", "identity fallback: slope out of bounds", "identity fallback: too few RANSAC inliers",
        "norm_r2_all missing", "slope", "norm_r2_all", "RANSAC inliers", "accepted", "identity fallback: other"]
