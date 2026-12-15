import csv
import os

import pytest

from psnorm import io as pio
from psnorm import preferred_imagery


@pytest.fixture
def path_map(monkeypatch):
    monkeypatch.delenv(pio.PATH_MAP_ENV, raising=False)
    return lambda *items: pio.set_path_map(list(items))


def test_remap_off_by_default(path_map):
    assert pio.remap_path("/mnt/f/site/raw/a.tif") == "/mnt/f/site/raw/a.tif"


def test_remap_prefix_whole_folders_only(path_map):
    path_map("/mnt/f=/mnt/e", "/old/cache/=/new/cache")
    assert pio.remap_path("/mnt/f/site/raw/a.tif") == "/mnt/e/site/raw/a.tif"
    assert pio.remap_path("/mnt/foo/a.tif") == "/mnt/foo/a.tif"
    assert pio.remap_path("/mnt/f") == "/mnt/e"
    assert pio.remap_path("/old/cache/x.tif") == "/new/cache/x.tif"
    assert pio.remap_path("") == ""


def test_set_path_map_rejects_bad_values(path_map):
    with pytest.raises(SystemExit):
        path_map("/mnt/f")
    with pytest.raises(SystemExit):
        path_map("=/mnt/e")


def test_preferred_imagery_registered_paths_remapped(path_map, tmp_path):
    manifest = tmp_path / "preferred_imagery.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene_id", "raw_analytic_path", "preferred_source",
                                          "preferred_analytic_path"])
        w.writeheader()
        w.writerow({"scene_id": "a", "raw_analytic_path": "/mnt/f/s/raw/a.tif", "preferred_source": "registered",
                    "preferred_analytic_path": "/mnt/f/s/affine_transform/a.tif"})
        w.writerow({"scene_id": "b", "raw_analytic_path": "/mnt/f/s/raw/b.tif", "preferred_source": "raw",
                    "preferred_analytic_path": "/mnt/f/s/raw/b.tif"})
    assert preferred_imagery.load_preferred_imagery(str(manifest))["a.tif"] == "/mnt/f/s/affine_transform/a.tif"
    path_map("/mnt/f=/mnt/e")
    loaded = preferred_imagery.load_preferred_imagery(str(manifest))
    assert loaded == {"a.tif": "/mnt/e/s/affine_transform/a.tif", "b.tif": None}


def test_path_map_reaches_child_processes(path_map):
    import subprocess
    import sys
    path_map("/mnt/f=/mnt/e")
    out = subprocess.run([sys.executable, "-c", "from psnorm import io; print(io.remap_path('/mnt/f/x'))"],
                         capture_output=True, text=True, check=True, env={**os.environ}).stdout.strip()
    assert out == "/mnt/e/x"
