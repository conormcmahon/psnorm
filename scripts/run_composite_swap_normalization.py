#!/usr/bin/env python3
"""Re-normalize the scenes of one or more composite groups against another
year's composite, e.g. the scenes assigned to solstice_2023 against
solstice_2024 when the 2023 composite is unusable (as with the June 2023
wildfire smoke, which made most 2023 fits fall back to the identity).

Run after scripts/run_composite_reference_pipeline.py. Its
composite_assignment.csv (in --normalization-dir) says which scenes belong
to each composite group; this script never changes that file or the
original group folders. Each --swap SOURCE=REFERENCE takes the scenes
assigned to <prefix>_SOURCE and normalizes them against
<prefix>_REFERENCE.tif, with output in
<normalization-dir>/<prefix>_SOURCE_vs_REFERENCE/ (the same layout as any
group folder: models/, masks/, summary.md, ...). Several swaps can be given
at once and several sources can share a reference, e.g.
--swap 2023=2024 --swap 2021=2022 --swap 2019=2020, or
--swap 2023=2024,2021=2022.

A scene the reference composite cannot correct every band of is skipped
and logged (see psnorm.composite_reference.composite_is_eligible): e.g. an
8-band scene against a composite built before 8-band data existed.

The pipeline options (--workers, --resume, --min-fit-pixels, --device,
--no-omnicloudmask, --preferred-imagery-manifest, ...) are the same as
run_composite_reference_pipeline.py's, and should be given the same values
as that run.

Tree sampling then reads these groups' fits in place of the originals with
scripts/sample_tree_points.py --group-dir, which this script prints at the
end, e.g. --group-dir solstice_2023=solstice_2023_vs_2024.

Usage:
    python scripts/run_composite_swap_normalization.py \\
        --input $ROOT/raw --composite-dir $ROOT/summer_solstice_composites \\
        --normalization-dir $ROOT/invariant_targets_composite_reference \\
        --preferred-imagery-manifest $ROOT/affine_transform/preferred_imagery.csv \\
        --swap 2023=2024 [--composite-cache-dir DIR] [--workers N] [--min-fit-pixels N] ...
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_multi_reference_pipeline import (  # noqa: E402
    _run_pipeline_kwargs, add_pipeline_arguments, log, workers_from_args,
)

from psnorm import composite_reference as cref  # noqa: E402
from psnorm import io as pio  # noqa: E402
from psnorm import pipeline, preferred_imagery  # noqa: E402

MANIFEST_NAME = "composite_swap_manifest.json"


def parse_swaps(values: list[str]) -> list[tuple[int, int]]:
    """[(source year, reference year)] from --swap values (SOURCE=REFERENCE,
    comma-separated or repeated)."""
    swaps = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            source, sep, reference = item.partition("=")
            if not sep or not source.strip().isdigit() or not reference.strip().isdigit():
                raise ValueError(f"--swap takes SOURCE=REFERENCE years, e.g. 2023=2024 (got {item!r})")
            swaps.append((int(source), int(reference)))
    sources = [s for s, _ in swaps]
    duplicated = sorted({s for s in sources if sources.count(s) > 1})
    if duplicated:
        raise ValueError(f"each source year can be swapped once; repeated: {duplicated}")
    if any(s == r for s, r in swaps):
        raise ValueError("a source year cannot be its own reference")
    return swaps


def read_assignment(normalization_dir: str) -> dict[str, list[str]]:
    """{composite name: [scene ids]} from composite_assignment.csv."""
    path = os.path.join(normalization_dir, "composite_assignment.csv")
    if not os.path.exists(path):
        raise SystemExit(f"No {path}: run scripts/run_composite_reference_pipeline.py first "
                         f"(--normalization-dir is its --output).")
    groups: dict[str, list[str]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            groups.setdefault(row["composite"], []).append(row["scene_id"])
    return groups


def swap_folder_name(prefix: str, source: int, reference: int) -> str:
    return f"{prefix}_{source}_vs_{reference}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="folder searched recursively for scenes (the raw archive)")
    parser.add_argument("--composite-dir", required=True)
    parser.add_argument("--normalization-dir", required=True,
                        help="--output of run_composite_reference_pipeline.py (holds composite_assignment.csv); "
                             "the swapped groups are written here too")
    parser.add_argument("--swap", action="append", required=True, metavar="SOURCE=REFERENCE",
                        help="normalize the scenes assigned to <prefix>_SOURCE against <prefix>_REFERENCE.tif, "
                             "e.g. 2023=2024. Repeatable, or comma-separated (2023=2024,2021=2022)")
    parser.add_argument("--composite-prefix", default="solstice", help="composites are <prefix>_<year>.tif")
    parser.add_argument("--window-days", type=float, default=14,
                        help="the --window-days the composites were built with (default 14)")
    parser.add_argument("--hemisphere", default="N", choices=["N", "S"])
    parser.add_argument("--eight-band-onset", default=None,
                        help="YYYY-MM-DD; default: the earliest 8-band scene's acquisition date")
    parser.add_argument("--min-band-coverage", type=float, default=cref.DEFAULT_MIN_BAND_COVERAGE)
    parser.add_argument("--composite-stat", default="median")
    parser.add_argument("--composite-cache-dir", default=None,
                        help="where the composites' single-statistic caches are (default: "
                             ".composite_reference_cache next to them); one folder per site")
    parser.add_argument("--dry-run", action="store_true", help="report what each swap would run, and stop")
    add_pipeline_arguments(parser)
    args = parser.parse_args()
    pio.set_path_map(args.path_map)
    try:
        swaps = parse_swaps(args.swap)
    except ValueError as exc:
        parser.error(str(exc))

    assignment = read_assignment(args.normalization_dir)
    composites = {c.year: c for c in cref.find_solstice_composites(
        args.composite_dir, prefix=args.composite_prefix, hemisphere=args.hemisphere, window_days=args.window_days)}
    missing = sorted({r for _, r in swaps if r not in composites})
    if missing:
        raise SystemExit(f"No {args.composite_prefix}_<year>.tif in '{args.composite_dir}' for reference "
                         f"year(s) {missing}.")

    scenes = pio.discover_scenes(args.input, recursive=True)
    if not scenes:
        raise SystemExit(f"No scenes found under '{args.input}'.")
    log(f"Discovered {len(scenes)} scenes.")
    if args.preferred_imagery_manifest:
        scenes = preferred_imagery.apply_preferred_imagery(scenes, args.preferred_imagery_manifest, log=log)
    by_id = {s.scene_id: s for s in scenes}
    band_names = cref.scene_band_names(scenes)
    onset = (datetime.strptime(args.eight_band_onset, "%Y-%m-%d") if args.eight_band_onset
             else cref.eight_band_onset(band_names, scenes))
    log(f"8-band data onset: {onset:%Y-%m-%d}" if onset else "No 8-band scenes.")

    plans = []
    for source, reference in swaps:
        source_name = f"{args.composite_prefix}_{source}"
        composite = composites[reference]
        ids = assignment.get(source_name, [])
        if not ids:
            log(f"WARNING: no scenes are assigned to {source_name} in composite_assignment.csv; skipping "
                f"{source}={reference}")
            continue
        not_found = [i for i in ids if i not in by_id]
        if not_found:
            log(f"  WARNING: {len(not_found)} {source_name} scenes not found under {args.input}: "
                f"{not_found[:5]}{' ...' if len(not_found) > 5 else ''}")
        coverage = cref.band_coverage(composite.path, stat=args.composite_stat, cache_dir=args.composite_cache_dir)
        composite_bands = cref.present_bands(coverage, args.min_band_coverage)
        group, ineligible = [], []
        for i in ids:
            if i not in by_id:
                continue
            if cref.composite_is_eligible(composite, composite_bands, band_names[i], onset):
                group.append(by_id[i])
            else:
                ineligible.append(i)
        counts = Counter(len(band_names[s.scene_id]) for s in group)
        log(f"{source_name} -> {composite.name}: {len(group)} scenes ({counts[4]} 4-band, {counts[8]} 8-band); "
            f"composite bands {composite_bands}")
        if ineligible:
            log(f"  {len(ineligible)} scenes skipped: {composite.name} cannot correct all their bands "
                f"(e.g. {ineligible[:3]})")
        plans.append((source, reference, composite, group, len(ineligible)))
    if args.dry_run or not plans:
        return

    workers = workers_from_args(args)
    manifest_path = os.path.join(args.normalization_dir, MANIFEST_NAME)
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    for source, reference, composite, group, n_ineligible in plans:
        folder = swap_folder_name(args.composite_prefix, source, reference)
        output_dir = os.path.join(args.normalization_dir, folder)
        log(f"=== {args.composite_prefix}_{source} against {composite.name}: {len(group)} scenes -> {output_dir} ===")
        record = {"source_composite": f"{args.composite_prefix}_{source}", "reference_composite": composite.path,
                  "n_scenes": len(group), "n_ineligible": n_ineligible, "argv": sys.argv,
                  "started": datetime.now().isoformat()}
        if group:
            try:
                result = pipeline.run_pipeline(
                    args.input, output_dir, reference_composite=composite.path, composite_stat=args.composite_stat,
                    composite_cache_dir=args.composite_cache_dir, min_composite_band_coverage=args.min_band_coverage,
                    scenes=group, workers=workers, log=log, **_run_pipeline_kwargs(args),
                )
                record.update(n_consensus_pixels=result.n_consensus_pixels,
                              status_counts=dict(Counter(r.status for r in result.scene_results)),
                              identity_fallback_bands=sum(r.n_identity_fallback_bands for r in result.scene_results))
                log(f"  done: status {record['status_counts']}, "
                    f"{record['identity_fallback_bands']} identity-fallback bands")
            except Exception as exc:
                log(f"  {folder} FAILED: {exc!r}")
                record["error"] = repr(exc)
        manifest[folder] = record
        # Written in place after every swap (renames are unreliable on some mounts).
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    done = [f"{args.composite_prefix}_{s}={swap_folder_name(args.composite_prefix, s, r)}"
            for s, r, _, _, _ in plans
            if "error" not in manifest.get(swap_folder_name(args.composite_prefix, s, r), {})]
    if done:
        log("For tree sampling (scripts/sample_tree_points.py), add: "
            + " ".join(f"--group-dir {g}" for g in done))
    log("Done.")


if __name__ == "__main__":
    main()
