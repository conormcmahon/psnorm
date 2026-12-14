#!/usr/bin/env python3
"""Turn the slim tree-sample dataset into one wide row per tree and clear
scene, with normalized reflectance and a per-band acceptance flag
(all_trees_sampled_reflectance).

Input: the --layout slim parquet dataset written by
scripts/sample_tree_points.py (point folders genus=<genus>/... below
--input, and --input/_scene_bands.parquet with the scene-and-band fields).
The point folders below genus may be one per tree (treeid=...) or groups of
trees (tree_group=...).

For each genus (every genus=... folder of --input, or those listed in
--genera-csv), the trees are ordered by id as text and taken
--trees-per-group at a time (tree_group 1, 2, ...). For each group:

1. The group's rows are joined to the scene-and-band fields on scene_id and
   band (rows without them are dropped).
2. reflectance_registered = reflectance_affine where selected_reflectance is
   "affine", else reflectance_original. Then
   reflectance_norm = reflectance_registered * norm_slope + norm_intercept / 10000
   (the intercept is stored in DN, i.e. reflectance x 10000).
3. norm_accepted is 1 where norm_r2_all > --min-norm-r2-all,
   --min-slope < norm_slope < --max-slope, norm_ransac_inliers >
   --min-ransac-inliers and norm_identity_fallback == 0; otherwise 0. All the
   comparisons are strict. It is null where any of those fields is null, e.g.
   a scene with no normalization model.
4. Only rows with udm2_clear == 1 are kept. The bands are spread into columns
   <band>_reflectance_original, <band>_norm_accepted and
   <band>_reflectance_norm, one row per tree and scene. A band the scene
   does not have (4-band scenes) is null.
5. NDVI is added from the red and nir columns: ndvi_original from the
   original reflectance, and ndvi_norm from the normalized reflectance.

Output: a parquet dataset at --output, in folders
genus=<genus>/tree_group=<n>/part-0.parquet (genus and tree_group are in
the folder names only, the standard hive layout). Each file has columns
date, treeid, scene_id, ndvi_original, ndvi_norm and the three band columns
for each of coastal_blue, blue, green, green_i, yellow, red, rededge and nir
(--no-original-reflectance leaves out <band>_reflectance_original). Rows are
sorted by treeid, date and scene_id. Each group is read --read-chunk trees
at a time to bound memory (about 4 GB for a 5000-tree group of the full
Philadelphia samples); the output does not depend on it.

This reproduces the R script (processOneGenus) that made
philadelphia/point_samples/all_trees_sampled_reflectance from
all_trees_sampled_slim, with the same defaults. The R script ordered the
trees by their treeid=... folder names; that is the "id as text" order.
Groups are counted from the trees that have samples in --input.
Checked against that dataset (Abies, and both Gleditsia groups: 10.9
million rows): same trees per group, rows, values and column types; the
R-made dataset on disk has no <band>_reflectance_original columns, which
--no-original-reflectance reproduces.

Finished groups are recorded in <output>/_done.txt. A rerun with --resume
skips them; without --resume every group is rewritten.

Usage:
    python scripts/sample_and_filter_trees.py \\
        --input  /mnt/e/E_Coast_PlanetScope/<site>/point_samples/all_trees_sampled_slim \\
        --output /mnt/e/E_Coast_PlanetScope/<site>/point_samples/all_trees_sampled_reflectance \\
        [--genera-csv genera.csv] [--trees-per-group 5000] \\
        [--min-slope 0.8] [--max-slope 1.25] [--min-norm-r2-all 0.9] [--min-ransac-inliers 5000] \\
        [--resume]
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

REFLECTANCE_SCALE = 10000.0  # norm_intercept is in DN (reflectance x 10000)
BANDS = ("coastal_blue", "blue", "green", "green_i", "yellow", "red", "rededge", "nir")
SCENE_TABLE_NAME = "_scene_bands.parquet"
DONE_NAME = "_done.txt"
POINT_COLUMNS = ["date", "scene_id", "band", "reflectance_original", "reflectance_affine",
                 "selected_reflectance", "udm2_clear"]
SCENE_COLUMNS = ["scene_id", "band", "norm_slope", "norm_intercept", "norm_r2_all", "norm_ransac_inliers",
                 "norm_identity_fallback"]


def log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def read_genera_csv(path: str) -> list[str]:
    """Genera from a CSV: its "genus" column if the header has one, else
    its first column (no header)."""
    with open(path, newline="") as f:
        rows = [row for row in csv.reader(f) if row and any(cell.strip() for cell in row)]
    if not rows:
        return []
    header = [cell.strip().lower() for cell in rows[0]]
    if "genus" in header:
        i = header.index("genus")
        values = [row[i] for row in rows[1:] if len(row) > i]
    else:
        values = [row[0] for row in rows]
    return [v.strip() for v in values if v.strip()]


def genus_folders(input_dir: str, genus_field: str) -> dict[str, str]:
    """{genus: folder} for every <genus_field>=... folder of the input."""
    prefix = f"{genus_field}="
    return {name[len(prefix):]: os.path.join(input_dir, name)
            for name in sorted(os.listdir(input_dir))
            if name.startswith(prefix) and os.path.isdir(os.path.join(input_dir, name))}


def tree_ids(genus_dir: str, dataset: ds.Dataset, id_field: str) -> list[str]:
    """The genus's tree ids as text, ordered as text: from the <id>=...
    folders where the trees have their own folders (as the R script read
    them), else from the id column."""
    prefix = f"{id_field}="
    folders = [name[len(prefix):] for name in os.listdir(genus_dir) if name.startswith(prefix)]
    if folders:
        return sorted(folders)
    ids = pc.unique(dataset.to_table(columns=[id_field]).column(id_field).combine_chunks())
    return sorted(str(v) for v in ids.to_pylist() if v is not None)


def acceptance(table: pa.Table, args) -> pa.ChunkedArray:
    """1 where the band's normalization passes every threshold, 0 where it
    fails one, null where any of the fields is null (R's NA arithmetic)."""
    slope = table.column("norm_slope")
    tests = [
        pc.greater(table.column("norm_r2_all"), args.min_norm_r2_all),
        pc.greater(slope, args.min_slope),
        pc.less(slope, args.max_slope),
        pc.greater(table.column("norm_ransac_inliers"), args.min_ransac_inliers),
        pc.equal(table.column("norm_identity_fallback"), 0),
    ]
    accepted = tests[0]
    for test in tests[1:]:
        accepted = pc.and_(accepted, test)  # null if either side is null
    return pc.cast(accepted, pa.int32())


def wide_group(dataset: ds.Dataset, scenes: pa.Table, ids: list[str], id_field: str, args) -> pa.Table | None:
    """One group's wide table (see the module docstring), or None where it
    has no clear rows."""
    id_type = dataset.schema.field(id_field).type
    wanted = pc.cast(pa.array(ids, type=pa.string()), id_type)
    columns = [id_field] + [c for c in POINT_COLUMNS if c != id_field]
    # udm2_clear is the same for all bands of a tree in a scene, so keeping
    # only clear rows before spreading the bands equals filtering after.
    rows = dataset.to_table(columns=columns,
                            filter=pc.field(id_field).isin(wanted) & (pc.field("udm2_clear") == 1))
    if rows.num_rows == 0:
        return None
    rows = rows.join(scenes, keys=["scene_id", "band"], join_type="inner")
    if rows.num_rows == 0:
        return None

    original = pc.cast(rows.column("reflectance_original"), pa.float64())
    affine = pc.cast(rows.column("reflectance_affine"), pa.float64())
    registered = pc.if_else(pc.equal(rows.column("selected_reflectance"), "affine"), affine, original)
    normalized = pc.add(pc.multiply(registered, rows.column("norm_slope")),
                        pc.divide(pc.cast(rows.column("norm_intercept"), pa.float64()), REFLECTANCE_SCALE))
    rows = pa.table({
        id_field: rows.column(id_field), "scene_id": rows.column("scene_id"), "date": rows.column("date"),
        "band": rows.column("band"), "reflectance_original": original, "reflectance_norm": normalized,
        "norm_accepted": acceptance(rows, args),
    })

    keys = [id_field, "scene_id"]
    wide = rows.group_by(keys + ["date"]).aggregate([])
    for band in BANDS:
        part = rows.filter(pc.equal(rows.column("band"), band))
        part = pa.table({
            id_field: part.column(id_field), "scene_id": part.column("scene_id"),
            f"{band}_reflectance_original": part.column("reflectance_original"),
            f"{band}_norm_accepted": part.column("norm_accepted"),
            f"{band}_reflectance_norm": part.column("reflectance_norm"),
        })
        wide = wide.join(part, keys=keys, join_type="left outer")

    def ndvi(kind: str) -> pa.ChunkedArray:
        nir, red = wide.column(f"nir_reflectance_{kind}"), wide.column(f"red_reflectance_{kind}")
        return pc.divide(pc.subtract(nir, red), pc.add(nir, red))

    out = {"date": wide.column("date"), id_field: wide.column(id_field), "scene_id": wide.column("scene_id"),
           "ndvi_original": ndvi("original"), "ndvi_norm": ndvi("norm")}
    names = ("norm_accepted", "reflectance_norm") if args.no_original_reflectance else \
        ("reflectance_original", "norm_accepted", "reflectance_norm")
    for band in BANDS:
        for name in names:
            out[f"{band}_{name}"] = wide.column(f"{band}_{name}")
    return pa.table(out)


def wide_group_in_chunks(dataset: ds.Dataset, scenes: pa.Table, ids: list[str], id_field: str, args) -> pa.Table | None:
    """wide_group over `ids`, read --read-chunk trees at a time (the long
    rows of a whole group can take many GB; the wide rows, clear scenes
    only, are several times smaller), sorted by tree, date and scene."""
    parts = []
    for start in range(0, len(ids), args.read_chunk):
        part = wide_group(dataset, scenes, ids[start:start + args.read_chunk], id_field, args)
        if part is not None:
            parts.append(part)
    if not parts:
        return None
    table = pa.concat_tables(parts)
    return table.sort_by([(id_field, "ascending"), ("date", "ascending"), ("scene_id", "ascending")])


def read_done(output: str) -> set[tuple[str, int]]:
    path = os.path.join(output, DONE_NAME)
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(g, int(n)) for g, n in (line.rstrip("\n").split("\t") for line in f if "\t" in line)}


def write_group(table: pa.Table, output: str, genus_field: str, genus: str, group: int) -> None:
    table = table.append_column(genus_field, pa.array([genus] * table.num_rows, type=pa.string()))
    table = table.append_column("tree_group", pa.array([group] * table.num_rows, type=pa.int32()))
    partitioning = ds.partitioning(pa.schema([(genus_field, pa.string()), ("tree_group", pa.int32())]),
                                   flavor="hive")
    ds.write_dataset(table, output, format="parquet", partitioning=partitioning,
                     basename_template="part-{i}.parquet", existing_data_behavior="overwrite_or_ignore",
                     preserve_order=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                        help="slim tree-sample dataset (sample_tree_points.py --format parquet --layout slim)")
    parser.add_argument("--scene-bands", default=None,
                        help=f"scene-and-band table (default: <input>/{SCENE_TABLE_NAME})")
    parser.add_argument("--output", required=True, help="output dataset folder")
    parser.add_argument("--genera-csv", default=None,
                        help="CSV of the genera to process (a 'genus' column, or the first column with no "
                             "header); default: every genus folder in --input")
    parser.add_argument("--trees-per-group", type=int, default=5000, help="trees per tree_group (default 5000)")
    parser.add_argument("--min-slope", type=float, default=1 / 1.25,
                        help="norm_accepted needs norm_slope above this (default 1/1.25 = 0.8)")
    parser.add_argument("--max-slope", type=float, default=1.25,
                        help="norm_accepted needs norm_slope below this (default 1.25)")
    parser.add_argument("--min-norm-r2-all", type=float, default=0.9,
                        help="norm_accepted needs norm_r2_all above this (default 0.9)")
    parser.add_argument("--min-ransac-inliers", type=int, default=5000,
                        help="norm_accepted needs norm_ransac_inliers above this (default 5000)")
    parser.add_argument("--no-original-reflectance", action="store_true",
                        help="leave out the <band>_reflectance_original columns (ndvi_original is kept), as in "
                             "philadelphia/point_samples/all_trees_sampled_reflectance")
    parser.add_argument("--read-chunk", type=int, default=250,
                        help="trees read at a time within a group (memory only; the output is the same)")
    parser.add_argument("--id-field", default="treeid")
    parser.add_argument("--genus-field", default="genus")
    parser.add_argument("--resume", action="store_true",
                        help=f"skip the groups recorded in <output>/{DONE_NAME} by an earlier run")
    args = parser.parse_args(argv)
    if args.trees_per_group < 1:
        parser.error("--trees-per-group must be at least 1")
    if args.read_chunk < 1:
        parser.error("--read-chunk must be at least 1")

    folders = genus_folders(args.input, args.genus_field)
    if args.genera_csv:
        wanted = read_genera_csv(args.genera_csv)
        missing = [g for g in wanted if g not in folders]
        if missing:
            log(f"WARNING: {len(missing)} genera in {args.genera_csv} have no folder in {args.input}: "
                f"{missing[:10]}{' ...' if len(missing) > 10 else ''}")
        genera = [g for g in wanted if g in folders]
    else:
        genera = list(folders)
    log(f"{len(genera)} genera to process")

    scene_path = args.scene_bands or os.path.join(args.input, SCENE_TABLE_NAME)
    scenes = ds.dataset(scene_path, format="parquet").to_table(columns=SCENE_COLUMNS)
    os.makedirs(args.output, exist_ok=True)
    done = read_done(args.output) if args.resume else set()
    if not args.resume and os.path.exists(os.path.join(args.output, DONE_NAME)):
        os.remove(os.path.join(args.output, DONE_NAME))

    start = time.time()
    n_rows = n_groups = 0
    for genus in genera:
        genus_dir = folders[genus]
        dataset = ds.dataset(genus_dir, format="parquet", partitioning="hive")
        ids = tree_ids(genus_dir, dataset, args.id_field)
        n_sets = -(-len(ids) // args.trees_per_group)
        for group in range(1, n_sets + 1):
            if (genus, group) in done:
                continue
            log(f"For {genus}, working on set {group} of {n_sets}")
            focal = ids[(group - 1) * args.trees_per_group:group * args.trees_per_group]
            table = wide_group_in_chunks(dataset, scenes, focal, args.id_field, args)
            if table is not None:
                write_group(table, args.output, args.genus_field, genus, group)
                n_rows += table.num_rows
            n_groups += 1
            with open(os.path.join(args.output, DONE_NAME), "a") as f:
                f.write(f"{genus}\t{group}\n")
    log(f"DONE: {n_rows} rows in {n_groups} groups under {args.output} ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
