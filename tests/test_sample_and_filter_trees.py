"""scripts/sample_and_filter_trees.py: the wide, filtered tree-reflectance
dataset made from a slim tree-sample dataset."""

import datetime
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import sample_and_filter_trees as saft  # noqa: E402

SCENES = {  # scene_id: (date, band names)
    "s8": (datetime.date(2023, 6, 20), ["blue", "green", "red", "nir", "coastal_blue", "green_i", "yellow",
                                        "rededge"]),
    "s4": (datetime.date(2019, 6, 21), ["blue", "green", "red", "nir"]),
}


def _make_slim(root, trees):
    """A slim dataset (genus=<g>/treeid=<id>/part-0.parquet plus
    _scene_bands.parquet). `trees`: {(genus, treeid): {scene_id: udm2_clear}}.
    Reflectance of a band is (band position + 1) / 100 + treeid / 10000;
    affine is original + 0.001."""
    os.makedirs(root, exist_ok=True)
    for (genus, treeid), scenes in trees.items():
        rows = []
        for scene_id, clear in scenes.items():
            date, bands = SCENES[scene_id]
            for i, band in enumerate(bands):
                original = (i + 1) / 100 + treeid / 10000
                rows.append({"date": date, "year": date.year, "month": date.month, "acquired": None,
                             "scene_id": scene_id, "band": band, "band_index": i + 1,
                             "reflectance_original": original, "reflectance_affine": original + 0.001,
                             "reflectance_tps": None,
                             "selected_reflectance": "affine" if scene_id == "s8" else "original",
                             "udm2_clear": clear, "pixel_col": 1, "pixel_row": 2})
        folder = os.path.join(root, f"genus={genus}", f"treeid={treeid}")
        os.makedirs(folder)
        table = pa.Table.from_pylist(rows).cast(pa.schema([
            ("date", pa.date32()), ("year", pa.int16()), ("month", pa.int8()), ("acquired", pa.timestamp("s")),
            ("scene_id", pa.string()), ("band", pa.string()), ("band_index", pa.int8()),
            ("reflectance_original", pa.float32()), ("reflectance_affine", pa.float32()),
            ("reflectance_tps", pa.float32()), ("selected_reflectance", pa.string()), ("udm2_clear", pa.int8()),
            ("pixel_col", pa.int32()), ("pixel_row", pa.int32())]))
        pq.write_table(table, os.path.join(folder, "part-0.parquet"))
    scene_rows = []
    for scene_id, (date, bands) in SCENES.items():
        for band in bands:
            row = {"scene_id": scene_id, "band": band, "norm_slope": 1.1, "norm_intercept": -20.0,
                   "norm_r2_all": 0.95, "norm_ransac_inliers": 6000, "norm_identity_fallback": 0}
            if scene_id == "s8" and band == "red":
                row["norm_slope"] = 1.3                        # outside the slope bounds -> 0
            if scene_id == "s8" and band == "rededge":
                row.update(norm_slope=None, norm_r2_all=None)  # no model -> null
            if scene_id == "s4" and band == "nir":
                row["norm_ransac_inliers"] = 5000              # not above the minimum (strict) -> 0
            scene_rows.append(row)
    pq.write_table(pa.Table.from_pylist(scene_rows).cast(pa.schema([
        ("scene_id", pa.string()), ("band", pa.string()), ("norm_slope", pa.float64()),
        ("norm_intercept", pa.float64()), ("norm_r2_all", pa.float64()), ("norm_ransac_inliers", pa.int32()),
        ("norm_identity_fallback", pa.int8())])), os.path.join(root, saft.SCENE_TABLE_NAME))
    return str(root)


def _read(output):
    frames = []
    for genus_dir in sorted(os.listdir(output)):
        if not genus_dir.startswith("genus="):
            continue
        for group_dir in sorted(os.listdir(os.path.join(output, genus_dir))):
            files = os.listdir(os.path.join(output, genus_dir, group_dir))
            assert files == ["part-0.parquet"]
            df = pd.read_parquet(os.path.join(output, genus_dir, group_dir, files[0]))
            frames.append(df.assign(genus=genus_dir[6:], tree_group=int(group_dir[11:])))
    return pd.concat(frames, ignore_index=True)


def test_wide_rows_match_the_r_script_rules(tmp_path):
    trees = {("Acer", 2): {"s8": 1, "s4": 1}, ("Acer", 10): {"s8": 1, "s4": 0}, ("Acer", 3): {"s8": 1},
             ("Quercus", 5): {"s4": 1}}
    slim = _make_slim(tmp_path / "slim", trees)
    out = str(tmp_path / "wide")
    saft.main(["--input", slim, "--output", out, "--trees-per-group", "2"])
    got = _read(out)

    # Groups: ids ordered as text (10, 2 | 3), as the R script's folder listing.
    groups = got.groupby(["genus", "treeid"]).tree_group.first().to_dict()
    assert groups == {("Acer", 10): 1, ("Acer", 2): 1, ("Acer", 3): 2, ("Quercus", 5): 1}
    # Only clear (tree, scene) pairs, one row each.
    assert sorted(zip(got.treeid, got.scene_id)) == [(2, "s4"), (2, "s8"), (3, "s8"), (5, "s4"), (10, "s8")]
    assert list(pq.read_schema(os.path.join(out, "genus=Acer", "tree_group=1", "part-0.parquet")).names[:5]) == \
        ["date", "treeid", "scene_id", "ndvi_original", "ndvi_norm"]

    row = got[(got.treeid == 2) & (got.scene_id == "s8")].iloc[0]
    blue_original = np.float32(1 / 100 + 2 / 10000)
    registered = float(np.float32(blue_original + 0.001))          # selected_reflectance "affine"
    assert row.blue_reflectance_original == pytest.approx(float(blue_original))
    assert row.blue_reflectance_norm == pytest.approx(registered * 1.1 - 20 / 10000)
    assert row.blue_norm_accepted == 1
    assert row.red_norm_accepted == 0                               # slope 1.3
    assert pd.isna(row.rededge_norm_accepted) and pd.isna(row.rededge_reflectance_norm)
    nir, red = row.nir_reflectance_norm, row.red_reflectance_norm
    assert row.ndvi_norm == pytest.approx((nir - red) / (nir + red))

    row4 = got[(got.treeid == 2) & (got.scene_id == "s4")].iloc[0]
    assert row4.nir_norm_accepted == 0                              # inliers 5000, not above 5000
    original = float(np.float32(1 / 100 + 2 / 10000))             # selected_reflectance "original"
    assert row4.blue_reflectance_norm == pytest.approx(original * 1.1 - 20 / 10000)
    assert pd.isna(row4.coastal_blue_reflectance_original)        # a 4-band scene: 8-band-only bands null


def test_thresholds_genera_list_resume_and_column_choice(tmp_path):
    trees = {("Acer", 2): {"s8": 1}, ("Quercus", 5): {"s4": 1}}
    slim = _make_slim(tmp_path / "slim", trees)
    genera = tmp_path / "genera.csv"
    genera.write_text("genus\nQuercus\nUlmus\n")
    out = str(tmp_path / "wide")
    saft.main(["--input", slim, "--output", out, "--genera-csv", str(genera), "--min-ransac-inliers", "4000",
               "--no-original-reflectance", "--read-chunk", "1"])
    got = _read(out)
    assert set(got.genus) == {"Quercus"}
    assert got.iloc[0].nir_norm_accepted == 1                       # 5000 > 4000
    assert not any(c.endswith("_reflectance_original") for c in got.columns) and "ndvi_original" in got

    # --resume skips recorded groups; without it they are redone.
    path = os.path.join(out, "genus=Quercus", "tree_group=1", "part-0.parquet")
    os.remove(path)
    saft.main(["--input", slim, "--output", out, "--genera-csv", str(genera), "--resume"])
    assert not os.path.exists(path)
    saft.main(["--input", slim, "--output", out, "--genera-csv", str(genera)])
    assert os.path.exists(path)


def test_read_genera_csv_with_and_without_header(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text("id,genus\n1,Acer\n2, Quercus \n")
    b = tmp_path / "b.csv"
    b.write_text("Acer\n\nUlmus\n")
    assert saft.read_genera_csv(str(a)) == ["Acer", "Quercus"]
    assert saft.read_genera_csv(str(b)) == ["Acer", "Ulmus"]
