"""Compare the solstice composites of different years at their shared
invariant pixels, to spot a year whose composite is off (e.g. 2023's,
darkened by wildfire smoke) and should be normalized against another
year's composite instead (scripts/run_composite_swap_normalization.py).

Run after normalization (scripts/run_composite_reference_pipeline.py): for
each pair of years it takes the pixels in the consensus mask of BOTH
years' normalization groups (<normalization-dir>/solstice_<year>/consensus/
consensus_mask.tif -- the candidate invariant pixels each group's fits
used), and for each band compares the two composites' --stat values there:

  n        pixels compared (in both consensus masks, valid in both composites)
  r2       squared Pearson correlation
  rmse     root mean square difference, reflectance units (x 10000)
  bias     mean of (later year - earlier year)
  slope    reduced-major-axis slope (standard deviation ratio, later year
           over earlier): unlike a least-squares slope it does not depend
           on which year is taken as x, so noise in one year does not pull it

The pixels compared are chosen as invariant, so a hazy composite shows
mostly as a contrast change (slope away from 1) and an offset (bias); r2
barely moves, since haze is close to a linear change. Philadelphia's 2023
composite (June 2023 smoke) is the one year flagged: its contrast is about
25 % below both 2022's and 2024's, and the normalization's slope bounds
(1/1.5 to 1.5) then rejected most 2023 scenes' fits.

Pixels on the same ground should be about equal in every year, so a pair
involving a bad composite stands out from its neighbours. The per-year
summary at the end compares each year with the years next to it and flags
one whose contrast differs from every neighbour's by more than
FLAG_LOG_SLOPE in |log slope|. By default only adjacent years are compared; --pairs all
compares every pair (to choose which year to normalize a bad one against).

Outputs: a CSV of every pair and band (--output, default
<normalization-dir>/composite_year_comparison.csv) and, next to it, one
heatmap figure per metric (composite_year_slope_comparison.png, _bias_,
_rmse_, _r2_): a panel per band, earlier year on x, later year on y, so a
bad year shows as a row and column of cells out of line with the rest.
--pairs all fills the triangle. The plots need matplotlib (--no-plots skips
them).

All the composites and consensus masks must share one grid (they do when
built by scripts/build_solstice_composite_reference.py for one site).

Example:
    python scripts/compare_composite_years.py \\
        --normalization-dir $ROOT/invariant_targets_composite_reference \\
        --composite-dir $ROOT/summer_solstice_composites
"""

from __future__ import annotations

import argparse
import csv
import glob
import itertools
import os
import re
import sys
import time

import numpy as np
from osgeo import gdal

gdal.UseExceptions()

BAND_ORDER = ["coastal_blue", "blue", "green_i", "green", "yellow", "red", "rededge", "nir"]
STRIP_ROWS = 256
FLAG_LOG_SLOPE = 0.15   # see print_year_summary
COLUMNS = ["year_a", "year_b", "band", "n", "r2", "rmse", "bias", "slope", "mean_a", "mean_b"]


def find_years(normalization_dir: str, composite_dir: str, prefix: str) -> list[int]:
    """Years with both a normalization group (<prefix>_<year>, not a swap
    folder) and a composite <prefix>_<year>.tif."""
    years = []
    for path in glob.glob(os.path.join(normalization_dir, f"{prefix}_*")):
        m = re.fullmatch(rf"{re.escape(prefix)}_(\d{{4}})", os.path.basename(path))
        if (m and os.path.exists(os.path.join(path, "consensus", "consensus_mask.tif"))
                and os.path.exists(os.path.join(composite_dir, f"{prefix}_{m.group(1)}.tif"))):
            years.append(int(m.group(1)))
    return sorted(years)


def read_mask(path: str) -> np.ndarray:
    return gdal.Open(path).ReadAsArray() != 0


def band_values(composite_path: str, stat: str, rows_cols_by_strip, n: int) -> dict[str, np.ndarray]:
    """{band: float32 values at the given pixels (NaN where nodata)} for
    the composite's <band>_<stat> bands. `rows_cols_by_strip` lists, per
    strip of STRIP_ROWS rows, (strip's first row, the indices into the
    output arrays, their rows within the strip, their columns)."""
    ds = gdal.Open(composite_path)
    out = {}
    for i in range(1, ds.RasterCount + 1):
        band = ds.GetRasterBand(i)
        name = band.GetDescription().strip()
        if not name.endswith(f"_{stat}"):
            continue
        nodata = band.GetNoDataValue()
        values = np.full(n, np.nan, dtype=np.float32)
        for row0, idx, rr, cc in rows_cols_by_strip:
            height = min(STRIP_ROWS, ds.RasterYSize - row0)
            strip = band.ReadAsArray(0, row0, ds.RasterXSize, height).astype(np.float32)
            v = strip[rr, cc]
            if nodata is not None:
                v[v == nodata] = np.nan
            values[idx] = v
        if np.isfinite(values).any():
            out[name[: -len(stat) - 1]] = values
    return out


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 3:
        return {"n": n, "r2": np.nan, "rmse": np.nan, "bias": np.nan, "slope": np.nan,
                "mean_a": np.nan, "mean_b": np.nan}
    a, b = a[ok].astype(np.float64), b[ok].astype(np.float64)
    da, db = a - a.mean(), b - b.mean()
    saa, sbb, sab = (da * da).sum(), (db * db).sum(), (da * db).sum()
    return {"n": n, "r2": sab * sab / (saa * sbb) if saa > 0 and sbb > 0 else np.nan,
            "rmse": float(np.sqrt(((b - a) ** 2).mean())), "bias": float((b - a).mean()),
            "slope": float(np.sign(sab) * np.sqrt(sbb / saa)) if saa > 0 and sbb > 0 else np.nan, "mean_a": float(a.mean()), "mean_b": float(b.mean())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--normalization-dir", required=True,
                        help="output of run_composite_reference_pipeline.py (holds <prefix>_<year>/consensus/)")
    parser.add_argument("--composite-dir", required=True, help="folder of the <prefix>_<year>.tif composites")
    parser.add_argument("--prefix", default="solstice", help="composite name prefix (default solstice)")
    parser.add_argument("--stat", default="median",
                        help="composite statistic compared (default median, the one normalization fits against)")
    parser.add_argument("--years", default=None, help="comma-separated years (default: every year found)")
    parser.add_argument("--pairs", choices=("adjacent", "all"), default="adjacent",
                        help="adjacent (default): each year with the next one; all: every pair of years")
    parser.add_argument("--flag-log-slope", type=float, default=FLAG_LOG_SLOPE,
                        help=f"flag a year whose |log slope| against every neighbouring year exceeds this "
                             f"(default {FLAG_LOG_SLOPE}, about a 16 %% contrast change)")
    parser.add_argument("--output", default=None,
                        help="CSV of every pair and band (default <normalization-dir>/composite_year_comparison.csv)")
    parser.add_argument("--no-plots", action="store_true",
                        help="skip the heatmaps (written by default next to the CSV, needs matplotlib)")
    args = parser.parse_args(argv)

    years = find_years(args.normalization_dir, args.composite_dir, args.prefix)
    if args.years:
        wanted = {int(y) for y in args.years.split(",") if y.strip()}
        years = [y for y in years if y in wanted]
    if len(years) < 2:
        raise SystemExit(f"need at least two years with a normalization group and a composite, found {years}")
    pairs = list(zip(years, years[1:])) if args.pairs == "adjacent" else list(itertools.combinations(years, 2))
    print(f"years {years}; {len(pairs)} pairs", flush=True)

    start = time.time()
    masks = {y: read_mask(os.path.join(args.normalization_dir, f"{args.prefix}_{y}", "consensus",
                                       "consensus_mask.tif")) for y in years}
    shape = next(iter(masks.values())).shape
    if any(m.shape != shape for m in masks.values()):
        raise SystemExit("the consensus masks are not all on one grid")
    union = np.zeros(shape, dtype=bool)
    for a, b in pairs:
        union |= masks[a] & masks[b]
    rows, cols = np.nonzero(union)          # row-major order
    n = rows.size
    print(f"consensus masks read: {', '.join(f'{y}: {int(m.sum())}' for y, m in masks.items())} pixels; "
          f"{n} pixels in both masks of some pair ({time.time() - start:.0f} s)", flush=True)
    in_pair = {(a, b): (masks[a] & masks[b])[rows, cols] for a, b in pairs}
    del masks, union

    strips = []
    bounds = np.searchsorted(rows, np.arange(0, shape[0] + STRIP_ROWS, STRIP_ROWS))
    for k in range(len(bounds) - 1):
        lo, hi = bounds[k], bounds[k + 1]
        if hi > lo:
            idx = np.arange(lo, hi)
            strips.append((k * STRIP_ROWS, idx, rows[idx] - k * STRIP_ROWS, cols[idx]))

    values = {}
    for y in sorted({y for p in pairs for y in p}):
        path = os.path.join(args.composite_dir, f"{args.prefix}_{y}.tif")
        ds = gdal.Open(path)
        if (ds.RasterYSize, ds.RasterXSize) != shape:
            raise SystemExit(f"{path} is {ds.RasterXSize} x {ds.RasterYSize}, the consensus masks "
                             f"{shape[1]} x {shape[0]}: not one grid")
        values[y] = band_values(path, args.stat, strips, n)
        print(f"{y}: read {len(values[y])} {args.stat} bands ({time.time() - start:.0f} s)", flush=True)

    results = []
    for a, b in pairs:
        sel = in_pair[(a, b)]
        bands = [band for band in BAND_ORDER if band in values[a] and band in values[b]]
        bands += sorted(set(values[a]) & set(values[b]) - set(bands))
        for band in bands:
            results.append({"year_a": a, "year_b": b, "band": band,
                            **compare(values[a][band][sel], values[b][band][sel])})

    output = args.output or os.path.join(args.normalization_dir, "composite_year_comparison.csv")
    with open(output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    print_report(results, years, args.stat, args.flag_log_slope)
    print(f"\nwrote {output}")
    if not args.no_plots:
        for path in write_plots(results, years, args.stat, args.flag_log_slope, output):
            print(f"wrote {path}")


def print_report(results: list[dict], years: list[int], stat: str, flag: float = FLAG_LOG_SLOPE) -> None:
    bands = [b for b in BAND_ORDER if any(r["band"] == b for r in results)]
    pairs = sorted({(r["year_a"], r["year_b"]) for r in results})
    by = {(r["year_a"], r["year_b"], r["band"]): r for r in results}
    for metric, fmt in (("r2", "{:7.3f}"), ("rmse", "{:7.0f}"), ("bias", "{:+7.0f}"), ("slope", "{:7.2f}")):
        print(f"\n{metric} of the {stat} composites at the pixels in both years' consensus masks")
        print(f"{'pair':<11}{'pixels':>9} " + " ".join(f"{b[:7]:>7}" for b in bands))
        for a, b in pairs:
            n = max((by[(a, b, band)]["n"] for band in bands if (a, b, band) in by), default=0)
            cells = [fmt.format(by[(a, b, band)][metric]) if (a, b, band) in by
                     and np.isfinite(by[(a, b, band)][metric]) else f"{'-':>7}" for band in bands]
            print(f"{a}-{b:<6}{n:>9} " + " ".join(cells))
    print_year_summary(results, years, flag)


def year_summary(results: list[dict], years: list[int]) -> list[dict]:
    """Per year, its comparisons with the years next to it (the previous and
    next year found; adjacent years differ least in real land cover):
    means over those pairs and bands of r2, rmse, |bias| and |log slope|,
    and the smallest per-pair mean |log slope| (a year is flagged only when
    it is out of line with every neighbour)."""
    out = []
    for i, y in enumerate(years):
        neighbours = [years[j] for j in (i - 1, i + 1) if 0 <= j < len(years)]
        per_pair = []
        for z in neighbours:
            a, b = min(y, z), max(y, z)
            rs = [r for r in results if (r["year_a"], r["year_b"]) == (a, b) and np.isfinite(r["r2"])]
            if rs:
                per_pair.append(rs)
        if not per_pair:
            continue
        rs = [r for pair in per_pair for r in pair]
        out.append({"year": y, "neighbours": len(per_pair),
                    "r2": float(np.mean([r["r2"] for r in rs])), "rmse": float(np.mean([r["rmse"] for r in rs])),
                    "abs_bias": float(np.mean([abs(r["bias"]) for r in rs])),
                    "abs_log_slope": float(np.mean([abs(np.log(r["slope"])) for r in rs])),
                    "min_pair_abs_log_slope": float(min(np.mean([abs(np.log(r["slope"])) for r in pair])
                                                        for pair in per_pair))})
    return out


def flag_year(summary: dict, flag: float) -> str:
    """"yes" for a year out of line with both its neighbours; "ambiguous"
    for a first or last year out of line with its one neighbour (either of
    the two could be the odd one); "" otherwise."""
    if summary["min_pair_abs_log_slope"] <= flag:
        return ""
    return "yes" if summary["neighbours"] >= 2 else "ambiguous"


def print_year_summary(results: list[dict], years: list[int], flag: float) -> None:
    print(f"\nper year, against the years next to it (means over those pairs and bands). |log slope| is the "
          f"contrast change (0.18 = 20 %): a year whose composite differs from EVERY neighbour by more than "
          f"{flag} is flagged as a candidate for normalizing against another year's composite")
    print(f"{'year':<6}{'nbrs':>5}{'r2':>8}{'rmse':>8}{'|bias|':>8}{'|log slope|':>13}")
    for s in year_summary(results, years):
        mark = {"yes": "   <- check", "ambiguous": "   <- check (or its only neighbour)"}.get(flag_year(s, flag), "")
        print(f"{s['year']:<6}{s['neighbours']:>5}{s['r2']:>8.3f}{s['rmse']:>8.0f}{s['abs_bias']:>8.0f}"
              f"{s['abs_log_slope']:>13.3f}{mark}")

# metric -> (title, colour map, centred on 0 (diverging), value format)
PLOTS = {
    "slope": ("log of RMA slope (contrast change, later / earlier year)", "RdBu_r", True, "{:+.2f}"),
    "bias": ("bias (later - earlier year, reflectance x 10000)", "RdBu_r", True, "{:+.0f}"),
    "rmse": ("RMSE (reflectance x 10000)", "Blues", False, "{:.0f}"),
    "r2": ("r\u00b2", "Blues_r", False, "{:.3f}"),
}


def plot_paths(output: str) -> dict[str, str]:
    """composite_year_comparison.csv -> composite_year_<metric>_comparison.png
    in the same folder (any other CSV name: <name>_<metric>.png)."""
    base = os.path.splitext(output)[0]
    if base.endswith("_comparison"):
        return {m: f"{base[:-len('_comparison')]}_{m}_comparison.png" for m in PLOTS}
    return {m: f"{base}_{m}.png" for m in PLOTS}


def write_plots(results: list[dict], years: list[int], stat: str, flag: float, output: str) -> list[str]:
    """One PNG per metric: a grid of per-band heatmaps, year A (earlier) on
    x, year B (later) on y, one cell per pair compared, the value printed in
    each cell. Slope and bias use a diverging scale centred on 0 (no
    change), RMSE and r2 a one-hue scale with the worse end dark. Flagged
    years (see flag_year) are named in the title and their tick labels are
    bold. Returns the paths written (none if matplotlib is missing)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: no plots written (pip install matplotlib)")
        return []

    bands = [b for b in BAND_ORDER if any(r["band"] == b for r in results)]
    bands += sorted({r["band"] for r in results} - set(bands))
    plotted = sorted({y for r in results for y in (r["year_a"], r["year_b"])})
    xs, ys = plotted[:-1], plotted[1:]                  # year A is always the earlier one
    flags = {s["year"]: flag_year(s, flag) for s in year_summary(results, years)}
    flagged = [y for y, f in flags.items() if f == "yes"]
    ambiguous = [y for y, f in flags.items() if f == "ambiguous"]
    by = {(r["year_a"], r["year_b"], r["band"]): r for r in results}

    ncols = min(4, len(bands))
    nrows = -(-len(bands) // ncols)
    cell = max(0.42, min(0.8, 5.0 / max(len(xs), 1)))  # inches per cell
    panel_w, panel_h = len(xs) * cell + 0.9, len(ys) * cell + 0.8
    written = []
    for metric, path in plot_paths(output).items():
        title, cmap_name, diverging, fmt = PLOTS[metric]
        grids = {}
        for band in bands:
            g = np.full((len(ys), len(xs)), np.nan)
            for i, b in enumerate(ys):
                for j, a in enumerate(xs):
                    r = by.get((a, b, band))
                    if r is not None and np.isfinite(r[metric]) and (metric != "slope" or r[metric] > 0):
                        g[i, j] = np.log(r[metric]) if metric == "slope" else r[metric]
            grids[band] = g
        finite = np.concatenate([g[np.isfinite(g)] for g in grids.values()])
        if finite.size == 0:
            continue
        if diverging:
            lim = float(np.max(np.abs(finite))) or 1.0
            vmin, vmax = -lim, lim
        else:
            vmin, vmax = float(finite.min()), float(finite.max())
            if vmin == vmax:
                vmin, vmax = vmin - 0.5, vmax + 0.5
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("white")
        norm = matplotlib.colors.Normalize(vmin, vmax)

        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_w + 1.4, nrows * panel_h + 1.1),
                                 squeeze=False, constrained_layout=True)
        for k, ax in enumerate(axes.flat):
            if k >= len(bands):
                ax.set_visible(False)
                continue
            band, g = bands[k], grids[bands[k]]
            im = ax.imshow(g, cmap=cmap, norm=norm, origin="lower", aspect="equal")
            for i in range(len(ys)):
                for j in range(len(xs)):
                    v = g[i, j]
                    if np.isfinite(v):
                        r, gr, bl, _ = cmap(norm(v))
                        ink = "white" if 0.299 * r + 0.587 * gr + 0.114 * bl < 0.5 else "#222222"
                        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7, color=ink)
            ax.set_title(band, fontsize=10)
            ax.set_xticks(range(len(xs)), [str(y) for y in xs], rotation=90, fontsize=8)
            ax.set_yticks(range(len(ys)), [str(y) for y in ys], fontsize=8)
            for lab in ax.get_xticklabels() + ax.get_yticklabels():
                if int(lab.get_text()) in flagged:
                    lab.set_fontweight("bold")
            ax.set_xticks(np.arange(-0.5, len(xs)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(ys)), minor=True)
            ax.grid(which="minor", color="#e6e6e6", linewidth=0.6)
            ax.tick_params(which="minor", length=0)
            for spine in ax.spines.values():
                spine.set_color("#bbbbbb")
            if k % ncols == 0:
                ax.set_ylabel("year B (later)", fontsize=9)
            if k >= len(bands) - ncols:
                ax.set_xlabel("year A (earlier)", fontsize=9)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label=title)
        note = []
        if flagged:
            note.append(f"flagged (|log slope| > {flag} against both neighbours): "
                        + ", ".join(map(str, flagged)))
        if ambiguous:
            note.append("end year out of line with its only neighbour: " + ", ".join(map(str, ambiguous)))
        fig.suptitle(f"{title}\n{stat} composites at pixels in both years' consensus masks"
                     + ("\n" + "; ".join(note) if note else ""), fontsize=11)
        with open(path, "wb") as f:            # opened, not renamed into place (network drives)
            fig.savefig(f, format="png", dpi=150)
        plt.close(fig)
        written.append(path)
    return written


if __name__ == "__main__":
    sys.exit(main())
