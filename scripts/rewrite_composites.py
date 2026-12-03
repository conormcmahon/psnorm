#!/usr/bin/env python3
"""Rewrite existing composites into the current output layout
(compositing.composite_creation_options: tiled, band-interleaved, LZW with
a floating-point predictor), reclaiming the orphaned space left by the
old strip-layout builder and making windowed reads fast.

For each composite: gdal.Translate into "<name>.rewrite.tif" next to it,
verify the copy (dimensions, georeferencing, band descriptions, nodata,
and exact equality of every pixel of every band), then overwrite the original with it in place. Not a
rename (on the virtiofs mount these composites live on, a rename leaves
the destination listed but unopenable) and not a delete (the host
refuses to delete the existing files). The verified copy exists on disk
throughout, so nothing is lost if the process dies mid-overwrite
(re-running finds the leftover copy, sees the original no longer
matches it, and redoes the overwrite).

Files already in the target layout are skipped, so re-running is safe.

Usage:
    python scripts/rewrite_composites.py /mnt/e/.../summer_solstice_composites [more paths...]
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time

import numpy as np
from osgeo import gdal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from psnorm import compositing  # noqa: E402

gdal.UseExceptions()

TILE_SIZE = 256
REWRITE_SUFFIX = ".rewrite.tif"


def find_composites(paths: list[str]) -> list[str]:
    found = []
    for p in paths:
        if os.path.isdir(p):
            found += glob.glob(os.path.join(p, "**", "*.tif"), recursive=True)
        else:
            found.append(p)
    return sorted(
        f for f in found
        if not os.path.basename(f).startswith(".")
        and "/." not in f.replace(os.sep, "/")  # skip hidden dirs, e.g. .composite_reference_cache
        and not f.endswith(REWRITE_SUFFIX)
    )


def layout_state(path: str) -> str:
    """"new" (already tiled + band-interleaved), "old", or "unreadable"
    (e.g. an original left half-overwritten by an interrupted run)."""
    try:
        ds = gdal.Open(path)
        new = (
            ds.GetRasterBand(1).GetBlockSize() == [TILE_SIZE, TILE_SIZE]
            and ds.GetMetadataItem("INTERLEAVE", "IMAGE_STRUCTURE") == "BAND"
        )
    except RuntimeError:
        return "unreadable"
    return "new" if new else "old"


def verify_copy(original: str, copy: str, rows_per_block: int = 128) -> None:
    """Raise unless `copy` matches `original` exactly: dimensions,
    georeferencing, band descriptions and nodata, and every pixel of every
    band (NaN-aware). Reading every block of the copy also proves each
    compressed tile decodes -- an earlier run produced a copy with a
    corrupt LZW tile (written while the machine was out of memory) that a
    sampled check could have missed."""
    a, b = gdal.Open(original), gdal.Open(copy)
    for attr in ("RasterXSize", "RasterYSize", "RasterCount"):
        if getattr(a, attr) != getattr(b, attr):
            raise RuntimeError(f"{attr} differs: {getattr(a, attr)} vs {getattr(b, attr)}")
    if a.GetGeoTransform() != b.GetGeoTransform():
        raise RuntimeError("geotransform differs")
    if a.GetProjection() != b.GetProjection():
        raise RuntimeError("projection differs")
    for i in range(1, a.RasterCount + 1):
        ba, bb = a.GetRasterBand(i), b.GetRasterBand(i)
        if ba.GetDescription() != bb.GetDescription() or ba.GetNoDataValue() != bb.GetNoDataValue():
            raise RuntimeError(f"band {i} description/nodata differs")
    height, width = a.RasterYSize, a.RasterXSize
    for y in range(0, height, rows_per_block):
        n = min(rows_per_block, height - y)
        if not np.array_equal(a.ReadAsArray(0, y, width, n), b.ReadAsArray(0, y, width, n), equal_nan=True):
            raise RuntimeError(f"pixel values differ in rows {y}..{y + n}")


def rewrite_one(path: str, log=print) -> int:
    """Rewrite `path` in place. Returns bytes reclaimed (may be negative)."""
    copy_path = path + REWRITE_SUFFIX
    old_size = os.path.getsize(path)

    def translate():
        t0 = time.time()
        ds = gdal.Translate(copy_path, path, format="GTiff",
                             creationOptions=compositing.composite_creation_options(TILE_SIZE))
        ds = None
        log(f"  translated in {time.time() - t0:.0f}s -> {os.path.getsize(copy_path) / 1e9:.2f} GB")

    def verify():
        t0 = time.time()
        verify_copy(path, copy_path)
        log(f"  verified (every pixel of every band, exact match) in {time.time() - t0:.0f}s")

    if not os.path.exists(copy_path):
        translate()
        verify()
    elif layout_state(path) == "old":
        # Overwriting hadn't started; the leftover copy may be a partial
        # translate, so it has to pass verification to be used.
        log("  found leftover rewrite copy from an earlier run; re-verifying it")
        try:
            verify()
        except Exception as exc:
            log(f"  leftover copy failed verification ({exc}); re-translating")
            os.remove(copy_path)
            translate()
            verify()
    else:
        # The original was being overwritten, which only starts after the
        # copy is verified -- finish the overwrite from it.
        log("  original was left mid-overwrite by an earlier run; finishing from the verified copy")

    new_size = os.path.getsize(copy_path)
    # Overwrite in place (truncate + write) rather than delete + copy: the
    # host side of this mount refuses to delete the existing composites
    # (EACCES) even though they can be opened for writing.
    shutil.copyfile(copy_path, path)
    if os.path.getsize(path) != new_size:
        raise RuntimeError(f"copy-back size mismatch for {path}; the verified copy is still at {copy_path}")
    os.remove(copy_path)
    return old_size - new_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="Composite files and/or directories (searched recursively).")
    parser.add_argument("--gdal-cache-mb", type=int, default=1024)
    args = parser.parse_args()
    gdal.SetCacheMax(args.gdal_cache_mb * 1024 * 1024)

    # Defensive: an original missing entirely but with its rewrite copy
    # present (e.g. removed by hand mid-run) is restored from the copy.
    for p in args.paths:
        pattern = os.path.join(p, "**", "*" + REWRITE_SUFFIX) if os.path.isdir(p) else p + REWRITE_SUFFIX
        for copy_path in glob.glob(pattern, recursive=True):
            original = copy_path[: -len(REWRITE_SUFFIX)]
            if not os.path.exists(original):
                print(f"Restoring {original} from its verified rewrite copy", flush=True)
                shutil.copyfile(copy_path, original)
                os.remove(copy_path)

    files = find_composites(args.paths)
    print(f"{len(files)} composite(s) found.", flush=True)
    run_start = time.time()
    total_reclaimed = 0
    for i, path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] {path} ({os.path.getsize(path) / 1e9:.2f} GB)", flush=True)
        if layout_state(path) == "new" and not os.path.exists(path + REWRITE_SUFFIX):
            print("  already in the target layout; skipping", flush=True)
            continue
        reclaimed = rewrite_one(path, log=lambda m: print(m, flush=True))
        total_reclaimed += reclaimed
        elapsed = time.time() - run_start
        print(f"  reclaimed {reclaimed / 1e9:.2f} GB (total {total_reclaimed / 1e9:.1f} GB); "
              f"{elapsed / 60:.1f} min elapsed", flush=True)
    print(f"DONE: reclaimed {total_reclaimed / 1e9:.1f} GB across {len(files)} file(s) "
          f"in {(time.time() - run_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
