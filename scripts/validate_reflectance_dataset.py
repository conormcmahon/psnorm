"""Summary statistics and checks for a finished all_trees_sampled_reflectance
dataset (the output of scripts/sample_and_filter_trees.py, or of the R
script it reproduces), run after the whole pipeline.

Reported (in <output-dir>/validation_report.md, and printed):
  - trees, genera, rows; the average number of distinct scenes per tree,
    overall and per year;
  - the fraction of observations (rows) and of scenes with norm_accepted,
    per band and for red and NIR together (what normalized NDVI needs);
  - the fraction of scenes (and of rows) read from the affine-registered
    imagery rather than the original (selected_reflectance in the slim
    dataset's _scene_bands.parquet; --scene-bands);
  - every period longer than --max-gap-days (default 7) with no scene whose
    red and NIR normalizations were both accepted, i.e. no normalized NDVI
    anywhere in the dataset (also in <output-dir>/ndvi_gaps.csv);
  - the same gaps within each year's growing season only (--season-start,
    --season-end; default March 1 to November 30), in
    <output-dir>/ndvi_gaps_growing_season.csv;
  - why observations were not accepted: each scene band's first failing
    test, in the order of sample_and_filter_trees.py's rule (no fit, the
    normalization's own identity fallback and its reason, a missing
    norm_r2_all, slope, norm_r2_all, RANSAC inliers; --min-slope etc. must
    be the values that dataset was made with), per band and, for red and
    NIR together, per year (<output-dir>/rejection_reasons*.csv; the
    per-band table gives counts of scenes and observations and their
    fractions within the band). Needs
    --scene-bands. Scenes whose recomputed acceptance disagrees with the
    dataset's norm_accepted are counted (a sign the thresholds differ);
  - per year: scenes, scenes per tree, the accepted fractions, the
    registration share and the longest gaps (also in
    <output-dir>/per_year.csv);
  - checks: duplicate (tree, scene) rows, normalized NDVI outside [-1, 1],
    negative normalized reflectance, trees with no normalized NDVI at all,
    and the distribution of each tree's own longest gap (all year, and
    within the growing season).

The dataset is read one file at a time (a genus=/tree_group= partition),
so its size is not limited by memory.

Example:
    python scripts/validate_reflectance_dataset.py \\
        --input $ROOT/point_samples/all_trees_sampled_reflectance \\
        --scene-bands $ROOT/point_samples/all_trees_sampled_slim/_scene_bands.parquet \\
        --output-dir $ROOT/point_samples/validation
(--output-dir defaults to <input>_validation.)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

BANDS = ["coastal_blue", "blue", "green", "green_i", "yellow", "red", "rededge", "nir"]
REASON_ORDER = ["no fit", "identity fallback: slope out of bounds", "identity fallback: too few RANSAC inliers",
                "identity fallback: other", "norm_r2_all missing", "slope", "norm_r2_all", "RANSAC inliers",
                "accepted"]


def parse_month_day(text: str) -> tuple[int, int]:
    month, day = (int(x) for x in text.split("-"))
    dt.date(2001, month, day)          # validates
    return month, day


def season_bounds(year: int, season) -> tuple[dt.date, dt.date]:
    (sm, sd), (em, ed) = season
    return dt.date(year, sm, sd), dt.date(year, em, ed)


def in_season(dates: pd.Series, season) -> np.ndarray:
    """Whether each date (datetime64) is within the growing season of its year."""
    (sm, sd), (em, ed) = season
    md = dates.dt.month.to_numpy() * 100 + dates.dt.day.to_numpy()
    return (md >= sm * 100 + sd) & (md <= em * 100 + ed)


def longest_steps(trees: np.ndarray, dates: np.ndarray, same_extra: np.ndarray | None = None) -> pd.Series:
    """Per tree, the longest run of days between consecutive dates (sorted
    by tree, then date) that has none of them; consecutive pairs where
    `same_extra` differs (e.g. another year) are not counted."""
    same = trees[1:] == trees[:-1]
    if same_extra is not None:
        same &= same_extra[1:] == same_extra[:-1]
    steps = (np.diff(dates) / np.timedelta64(1, "D")).astype(int) - 1
    longest = pd.Series(np.where(same, steps, 0)).groupby(trees[1:]).max()
    return longest.reindex(pd.unique(trees), fill_value=0)


def classify(sb: pd.DataFrame, args) -> pd.Series:
    """Each scene band's first failing test, in the order of
    sample_and_filter_trees.acceptance (see REASON_ORDER)."""
    reason = pd.Series("accepted", index=sb.index, dtype=object)
    fallback_text = sb.norm_fallback_reason.fillna("")
    checks = [
        ("RANSAC inliers", ~(sb.norm_ransac_inliers > args.min_ransac_inliers)),
        ("norm_r2_all", ~(sb.norm_r2_all > args.min_norm_r2_all)),
        ("slope", ~((sb.norm_slope > args.min_slope) & (sb.norm_slope < args.max_slope))),
        ("norm_r2_all missing", sb.norm_r2_all.isna()),
        ("identity fallback: other", sb.norm_identity_fallback == 1),
        ("identity fallback: too few RANSAC inliers",
         (sb.norm_identity_fallback == 1) & fallback_text.str.startswith("only")),
        ("identity fallback: slope out of bounds",
         (sb.norm_identity_fallback == 1) & fallback_text.str.startswith("slope")),
        ("no fit", sb.norm_slope.isna() | sb.norm_identity_fallback.isna() | sb.norm_ransac_inliers.isna()),
    ]
    for name, failed in checks:            # last assignment wins: the first test in REASON_ORDER
        reason[failed.fillna(True).to_numpy(dtype=bool)] = name
    return reason


def find_gaps(good_dates, start: dt.date, end: dt.date, max_gap_days: int) -> list[dict]:
    """Periods of more than `max_gap_days` days within [start, end] that
    contain none of `good_dates`: {first_day, last_day, days, last_good,
    next_good}."""
    good = sorted(d for d in set(good_dates) if start <= d <= end)
    gaps = []
    bounds = [start - dt.timedelta(days=1)] + good + [end + dt.timedelta(days=1)]
    for before, after in zip(bounds, bounds[1:]):
        days = (after - before).days - 1
        if days > max_gap_days:
            gaps.append({"first_day": before + dt.timedelta(days=1), "last_day": after - dt.timedelta(days=1),
                         "days": days, "last_good": before if before >= start else None,
                         "next_good": after if after <= end else None})
    return gaps


class Totals:
    def __init__(self, bands):
        self.bands = bands
        self.rows = 0
        self.trees = 0
        self.genera = set()
        self.tree_scenes = 0
        self.duplicates = 0
        self.ndvi_out_of_range = 0
        self.ndvi_rows = 0
        self.negative = {b: 0 for b in bands}
        self.present = {b: 0 for b in bands}
        self.accepted_rows = {b: 0 for b in bands}
        self.both_rows = 0
        self.trees_without_ndvi = 0
        self.tree_longest_gap = []
        self.tree_longest_season_gap = []
        self.year_tree_scenes = {}  # year -> sum over trees of distinct scenes that year
        self.year_trees = {}        # year -> trees with any observation that year
        self.scenes = {}            # scene_id -> (date, {band: accepted (0/1, or -1 if absent)})
        self.scene_rows = {}        # scene_id -> rows


def summarize_file(path: str, genus: str | None, t: Totals, season) -> None:
    cols = ["date", "treeid", "scene_id", "ndvi_norm"]
    schema = pq.read_schema(path)
    acc = {b: f"{b}_norm_accepted" for b in t.bands if f"{b}_norm_accepted" in schema.names}
    refl = {b: f"{b}_reflectance_norm" for b in t.bands if f"{b}_reflectance_norm" in schema.names}
    df = pq.read_table(path, columns=cols + list(acc.values()) + list(refl.values())).to_pandas()
    if df.empty:
        return
    if genus is not None:
        t.genera.add(genus)
    t.rows += len(df)
    t.trees += df.treeid.nunique()
    pairs = df[["treeid", "scene_id"]].drop_duplicates()
    t.tree_scenes += len(pairs)
    t.duplicates += len(df) - len(pairs)
    years = pd.to_datetime(df.date).dt.year
    per_year = df.assign(year=years)[["treeid", "scene_id", "year"]].drop_duplicates()
    for year, g in per_year.groupby("year"):
        t.year_tree_scenes[year] = t.year_tree_scenes.get(year, 0) + len(g)
        t.year_trees[year] = t.year_trees.get(year, 0) + g.treeid.nunique()
    ndvi = df.ndvi_norm.to_numpy(dtype=float)
    t.ndvi_rows += int(np.isfinite(ndvi).sum())
    t.ndvi_out_of_range += int((np.abs(ndvi) > 1).sum())
    for b, c in refl.items():
        v = df[c].to_numpy(dtype=float)
        t.negative[b] += int((v < 0).sum())
    for b, c in acc.items():
        v = df[c].to_numpy(dtype=float)
        t.present[b] += int(np.isfinite(v).sum())
        t.accepted_rows[b] += int((v == 1).sum())
    both = (df.get(acc.get("red"), pd.Series(0, index=df.index)).fillna(0).to_numpy() == 1) & \
           (df.get(acc.get("nir"), pd.Series(0, index=df.index)).fillna(0).to_numpy() == 1)
    t.both_rows += int(both.sum())

    # scene-level acceptance (the same for every tree in a scene)
    first = df.drop_duplicates("scene_id")
    for row in first.itertuples(index=False):
        sid = row.scene_id
        if sid not in t.scenes:
            flags = {b: (-1 if pd.isna(getattr(row, c)) else int(getattr(row, c))) for b, c in acc.items()}
            t.scenes[sid] = (row.date, flags)
    for sid, n in df.scene_id.value_counts().items():
        t.scene_rows[sid] = t.scene_rows.get(sid, 0) + int(n)

    # each tree's own longest stretch without normalized NDVI (between its first and last such date)
    good = df.loc[both, ["treeid", "date"]].drop_duplicates().sort_values(["treeid", "date"])
    trees_with = good.treeid.nunique()
    t.trees_without_ndvi += df.treeid.nunique() - trees_with
    if len(good):
        d = pd.to_datetime(good.date)
        t.tree_longest_gap.extend(longest_steps(good.treeid.to_numpy(), d.to_numpy()).tolist())
        # within one growing season only (between a tree's first and last such date that season)
        keep = in_season(d, season)
        if keep.any():
            ds_ = d[keep]
            t.tree_longest_season_gap.extend(
                longest_steps(good.treeid.to_numpy()[keep], ds_.to_numpy(), ds_.dt.year.to_numpy()).tolist())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="the all_trees_sampled_reflectance dataset folder")
    parser.add_argument("--scene-bands", default=None,
                        help="the slim dataset's _scene_bands.parquet, for the registration share (default: "
                             "all_trees_sampled_slim/_scene_bands.parquet next to --input, if there)")
    parser.add_argument("--output-dir", default=None,
                        help="where the report and CSVs go (default <input>_validation)")
    parser.add_argument("--max-gap-days", type=int, default=7,
                        help="report periods of more than this many days without normalized NDVI (default 7)")
    parser.add_argument("--start", default=None, help="first day of the period checked for gaps (default: the "
                                                      "first date in the dataset)")
    parser.add_argument("--end", default=None, help="last day checked (default: the last date in the dataset)")
    parser.add_argument("--season-start", default="03-01",
                        help="first day (MM-DD) of each year's growing season for the growing-season gap report "
                             "(default 03-01)")
    parser.add_argument("--season-end", default="11-30",
                        help="last day (MM-DD) of the growing season (default 11-30; after --season-start)")
    parser.add_argument("--min-slope", type=float, default=1 / 1.25,
                        help="for the rejection reasons: sample_and_filter_trees.py's --min-slope (default 0.8)")
    parser.add_argument("--max-slope", type=float, default=1.25, help="likewise its --max-slope (default 1.25)")
    parser.add_argument("--min-norm-r2-all", type=float, default=0.9,
                        help="likewise its --min-norm-r2-all (default 0.9)")
    parser.add_argument("--min-ransac-inliers", type=int, default=5000,
                        help="likewise its --min-ransac-inliers (default 5000)")
    args = parser.parse_args(argv)
    try:
        season = (parse_month_day(args.season_start), parse_month_day(args.season_end))
    except ValueError:
        parser.error("--season-start and --season-end take MM-DD")
    if season[0] >= season[1]:
        parser.error("--season-end must be after --season-start (a season across the new year is not supported)")

    start_time = time.time()
    dataset = ds.dataset(args.input, format="parquet", partitioning="hive")
    files = sorted(dataset.files)
    if not files:
        raise SystemExit(f"no parquet files under {args.input}")
    t = Totals(BANDS)
    for i, path in enumerate(files, start=1):
        genus = next((p[6:] for p in path.split(os.sep) if p.startswith("genus=")), None)
        summarize_file(path, genus, t, season)
        if i % 10 == 0 or i == len(files):
            print(f"[{i}/{len(files)} files] {t.rows} rows, {len(t.scenes)} scenes, "
                  f"{time.time() - start_time:.0f} s", flush=True)
    if not t.genera:
        t.genera = {"(no genus partition)"}

    scenes = pd.DataFrame([{"scene_id": s, "date": d, **{f"acc_{b}": f.get(b, -1) for b in BANDS}}
                           for s, (d, f) in t.scenes.items()])
    scenes["date"] = pd.to_datetime(scenes.date).dt.date
    scenes["rows"] = scenes.scene_id.map(t.scene_rows)
    scenes["ndvi_ok"] = (scenes.acc_red == 1) & (scenes.acc_nir == 1)
    scenes["year"] = [d.year for d in scenes.date]

    scene_bands = args.scene_bands or os.path.join(os.path.dirname(os.path.normpath(args.input)),
                                                   "all_trees_sampled_slim", "_scene_bands.parquet")
    have_registration = os.path.exists(scene_bands)
    if have_registration:
        sb = pq.read_table(scene_bands, columns=[
            "scene_id", "band", "selected_reflectance", "norm_slope", "norm_r2_all", "norm_ransac_inliers",
            "norm_identity_fallback", "norm_fallback_reason"]).to_pandas()
        sel = sb.drop_duplicates("scene_id").set_index("scene_id").selected_reflectance
        scenes["source"] = scenes.scene_id.map(sel).fillna("unknown")
        sb = sb[sb.scene_id.isin(set(scenes.scene_id)) & sb.band.isin(BANDS)].copy()
        sb["reason"] = classify(sb, args)
    else:
        print(f"no scene-band table at {scene_bands}: registration share not reported", flush=True)

    start = dt.date.fromisoformat(args.start) if args.start else min(scenes.date)
    end = dt.date.fromisoformat(args.end) if args.end else max(scenes.date)
    gaps = find_gaps(scenes.loc[scenes.ndvi_ok, "date"], start, end, args.max_gap_days)
    season_gaps = []
    for year in sorted(scenes.year.unique()):
        s0, s1 = season_bounds(year, season)
        if max(s0, start) <= min(s1, end):
            season_gaps += [{"year": year, **g} for g in find_gaps(scenes.loc[scenes.ndvi_ok, "date"],
                                                                     max(s0, start), min(s1, end), -1)]

    out = args.output_dir or os.path.normpath(args.input) + "_validation"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "ndvi_gaps.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["first_day", "last_day", "days", "last_good", "next_good"])
        w.writeheader()
        w.writerows(gaps)
    with open(os.path.join(out, "ndvi_gaps_growing_season.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["year", "first_day", "last_day", "days", "last_good", "next_good"])
        w.writeheader()
        w.writerows(g for g in season_gaps if g["days"] > args.max_gap_days)

    reasons = None
    if have_registration:
        reasons = write_reasons(sb, scenes, out)

    per_year = []
    for year, g in scenes.groupby("year"):
        ygaps = find_gaps(g.loc[g.ndvi_ok, "date"], max(start, dt.date(year, 1, 1)),
                          min(end, dt.date(year, 12, 31)), -1)
        row = {"year": year, "scenes": len(g), "scene_dates": g.date.nunique(), "rows": int(g.rows.sum()),
               "scenes_red_nir_accepted": round(g.ndvi_ok.mean(), 4),
               "rows_red_nir_accepted": round((g.rows * g.ndvi_ok).sum() / g.rows.sum(), 4),
               "dates_with_ndvi": g.loc[g.ndvi_ok, "date"].nunique(),
               "longest_gap_days": max((x["days"] for x in ygaps), default=0),
               f"gaps_over_{args.max_gap_days}_days": sum(x["days"] > args.max_gap_days for x in ygaps),
               "season_longest_gap_days": max((x["days"] for x in season_gaps if x["year"] == year), default=0),
               f"season_gaps_over_{args.max_gap_days}_days": sum(x["days"] > args.max_gap_days
                                                                 for x in season_gaps if x["year"] == year),
               "trees_observed": t.year_trees.get(year, 0),
               "scenes_per_tree": round(t.year_tree_scenes.get(year, 0) / max(t.trees, 1), 1),
               "scenes_per_observed_tree": round(t.year_tree_scenes.get(year, 0) / max(t.year_trees.get(year, 0), 1),
                                                 1)}
        if have_registration:
            row["scenes_affine"] = round((g.source == "affine").mean(), 4)
        per_year.append(row)
    pd.DataFrame(per_year).to_csv(os.path.join(out, "per_year.csv"), index=False)

    lines = report_lines(args, t, scenes, gaps, per_year, have_registration, scene_bands, start, end,
                         season_gaps, season, reasons)
    with open(os.path.join(out, "validation_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}/: validation_report.md, per_year.csv, ndvi_gaps.csv, ndvi_gaps_growing_season.csv"
          + (", rejection_reasons.csv, rejection_reasons_red_nir_by_year.csv" if reasons else "")
          + f" ({time.time() - start_time:.0f} s)")


def write_reasons(sb: pd.DataFrame, scenes: pd.DataFrame, out: str) -> dict:
    """The rejection-reason tables (see the module docstring)."""
    rows = scenes.set_index("scene_id").rows
    sb = sb.assign(rows=sb.scene_id.map(rows).fillna(0).astype(np.int64))
    by_band = (sb.groupby(["band", "reason"]).agg(scenes=("scene_id", "size"), observations=("rows", "sum"))
               .reset_index())
    by_band["band"] = pd.Categorical(by_band.band, [b for b in BANDS if b in set(by_band.band)], ordered=True)
    by_band["reason"] = pd.Categorical(by_band.reason, REASON_ORDER, ordered=True)
    by_band = by_band.sort_values(["band", "reason"])
    totals = by_band.groupby("band", observed=True)[["scenes", "observations"]].transform("sum")
    by_band["fraction_scenes"] = (by_band.scenes / totals.scenes.where(totals.scenes > 0)).round(6)
    by_band["fraction_observations"] = (by_band.observations
                                        / totals.observations.where(totals.observations > 0)).round(6)
    by_band.to_csv(os.path.join(out, "rejection_reasons.csv"), index=False)

    # red and NIR together: the red band's reason, or the NIR band's where red passed
    wide = sb[sb.band.isin(["red", "nir"])].pivot_table(index="scene_id", columns="band", values="reason",
                                                         aggfunc="first")
    combined = wide.get("red", pd.Series("no fit", index=wide.index)).fillna("no fit")
    if "nir" in wide:
        combined = combined.where(combined != "accepted", wide["nir"].fillna("no fit"))
    combo = scenes.set_index("scene_id")[["year", "rows"]].join(combined.rename("reason"), how="left")
    combo["reason"] = combo.reason.fillna("no fit")
    by_year = combo.reset_index().pivot_table(index="year", columns="reason", values="scene_id", aggfunc="count",
                                              fill_value=0)
    by_year = by_year[[r for r in REASON_ORDER if r in by_year.columns]]
    by_year.to_csv(os.path.join(out, "rejection_reasons_red_nir_by_year.csv"))

    # disagreement with the dataset's own norm_accepted (scene level)
    flags = scenes.set_index("scene_id")
    mismatched = 0
    for band in BANDS:
        sub = sb[sb.band == band].set_index("scene_id")
        if f"acc_{band}" not in flags or sub.empty:
            continue
        mine = sub.reason == "accepted"
        theirs = flags.loc[sub.index, f"acc_{band}"] == 1
        mismatched += int((mine != theirs).sum())
    return {"by_band": by_band, "combo": combo, "by_year": by_year, "mismatched": mismatched}


def pct(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def report_lines(args, t, scenes, gaps, per_year, have_registration, scene_bands, start, end,
                 season_gaps, season, reasons) -> list[str]:
    L = [f"# Validation of {args.input}", "", f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}.", "",
         "## Totals", "",
         f"- Trees: {t.trees:,}",
         f"- Genera: {len(t.genera):,}",
         f"- Rows (tree observations): {t.rows:,}",
         f"- Scenes: {len(scenes):,} on {scenes.date.nunique():,} dates, {start} to {end}",
         f"- Distinct scenes per tree: {t.tree_scenes / max(t.trees, 1):.1f} on average",
         "", "## Normalization accepted", "",
         "| band | rows with band | rows accepted | scenes accepted |", "|---|---:|---:|---:|"]
    for b in BANDS:
        if t.present[b]:
            has = scenes[f"acc_{b}"] >= 0
            L.append(f"| {b} | {t.present[b]:,} | {pct(t.accepted_rows[b] / t.present[b])} | "
                     f"{pct((scenes.loc[has, f'acc_{b}'] == 1).mean())} |")
    L.append(f"| **red and NIR** (normalized NDVI) | {t.rows:,} | {pct(t.both_rows / t.rows)} | "
             f"{pct(scenes.ndvi_ok.mean())} |")
    L += ["", "## Registration", ""]
    if have_registration:
        for source, g in scenes.groupby("source"):
            L.append(f"- {source}: {pct(len(g) / len(scenes))} of scenes, {pct(g.rows.sum() / scenes.rows.sum())} "
                     f"of rows")
        L.append(f"- (from {scene_bands})")
    else:
        L.append(f"- not reported: no scene-band table at {scene_bands} (give --scene-bands)")
    L += ["", f"## Periods of more than {args.max_gap_days} days without normalized NDVI", "",
          f"No scene in these periods had both its red and NIR normalization accepted ({len(gaps)} periods, "
          f"{sum(g['days'] for g in gaps):,} days in all):", "",
          "| first day | last day | days |", "|---|---|---:|"]
    L += [f"| {g['first_day']} | {g['last_day']} | {g['days']} |" for g in gaps] or ["| (none) | | |"]
    (sm, sd), (em, ed) = season
    long_season = [g for g in season_gaps if g["days"] > args.max_gap_days]
    L += ["", f"## Growing season ({sm:02d}-{sd:02d} to {em:02d}-{ed:02d}): periods of more than "
              f"{args.max_gap_days} days without normalized NDVI", "",
          f"{len(long_season)} periods, {sum(g['days'] for g in long_season):,} days in all:", "",
          "| year | first day | last day | days |", "|---:|---|---|---:|"]
    L += [f"| {g['year']} | {g['first_day']} | {g['last_day']} | {g['days']} |" for g in long_season] \
        or ["| (none) | | | |"]
    if reasons:
        L += ["", "## Why observations were not accepted", "",
              "Each scene band's first failing test, in the order of sample_and_filter_trees.py's rule "
              f"(slope in ({args.min_slope:.3g}, {args.max_slope:.3g}), norm_r2_all > {args.min_norm_r2_all}, "
              f"RANSAC inliers > {args.min_ransac_inliers}). Share of scenes (of observations).", ""]
        bb = reasons["by_band"]
        bands = [b for b in BANDS if b in set(bb.band.astype(str))]
        L += ["| reason | " + " | ".join(bands) + " |", "|---|" + "---:|" * len(bands)]
        for reason in REASON_ORDER:
            cells = []
            for b in bands:
                sub = bb[bb.band.astype(str) == b]
                hit = sub[sub.reason.astype(str) == reason]
                cells.append(f"{pct(hit.scenes.sum() / sub.scenes.sum())} ({pct(hit.observations.sum() / max(sub.observations.sum(), 1))})"
                             if len(hit) and hit.scenes.sum() else "-")
            L.append(f"| {reason} | " + " | ".join(cells) + " |")
        by_year = reasons["by_year"]
        L += ["", "Red and NIR together (the red band's reason, else the NIR band's): scenes per year", "",
              "| year | " + " | ".join(by_year.columns) + " |", "|---:|" + "---:|" * len(by_year.columns)]
        for year, r in by_year.iterrows():
            L.append(f"| {year} | " + " | ".join(f"{int(v):,}" for v in r.values) + " |")
        L.append("")
        L.append(f"Scene bands whose recomputed acceptance differs from the dataset's norm_accepted: "
                 f"{reasons['mismatched']:,} (should be 0; otherwise the thresholds above differ from the "
                 f"ones the dataset was made with)")
    L += ["", "## Per year", "", "Scenes per tree: distinct scenes per tree that year, over all trees "
          "(over the trees observed that year in brackets). Longest gaps without normalized NDVI, in days, "
          "over the year and within its growing season.", "",
          "| year | scenes | dates | dates with NDVI | scenes per tree | scenes red+NIR accepted | "
          "longest gap | gaps | season longest gap | season gaps | " + ("scenes affine |" if have_registration else ""),
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if have_registration else "")]
    gap_key = f"gaps_over_{args.max_gap_days}_days"
    season_key = f"season_gaps_over_{args.max_gap_days}_days"
    for r in per_year:
        L.append(f"| {r['year']} | {r['scenes']:,} | {r['scene_dates']} | {r['dates_with_ndvi']} | "
                 f"{r['scenes_per_tree']} ({r['scenes_per_observed_tree']}) | "
                 f"{pct(r['scenes_red_nir_accepted'])} | {r['longest_gap_days']} | {r[gap_key]} | "
                 f"{r['season_longest_gap_days']} | {r[season_key]} | "
                 + (f"{pct(r['scenes_affine'])} |" if have_registration else ""))
    lg = np.array(t.tree_longest_gap)
    L += ["", "## Checks", "",
          f"- Duplicate (tree, scene) rows: {t.duplicates:,}",
          f"- Normalized NDVI outside [-1, 1]: {t.ndvi_out_of_range:,} of {t.ndvi_rows:,} rows",
          "- Negative normalized reflectance: " + ", ".join(f"{b} {t.negative[b]:,}" for b in BANDS
                                                           if t.present[b]),
          f"- Trees with no normalized NDVI at all: {t.trees_without_ndvi:,}"]
    if lg.size:
        q = np.percentile(lg, [50, 90, 99])
        L.append(f"- Each tree's longest stretch without normalized NDVI (days, between its first and last such "
                 f"date): median {q[0]:.0f}, 90th percentile {q[1]:.0f}, 99th {q[2]:.0f}, max {lg.max()}")
    sg = np.array(t.tree_longest_season_gap)
    if sg.size:
        q = np.percentile(sg, [50, 90, 99])
        L.append(f"- The same within one growing season ({sm:02d}-{sd:02d} to {em:02d}-{ed:02d}; per tree and "
                 f"season, between its first and last such date): median {q[0]:.0f}, 90th percentile "
                 f"{q[1]:.0f}, 99th {q[2]:.0f}, max {sg.max()}")
    return L


if __name__ == "__main__":
    sys.exit(main())
