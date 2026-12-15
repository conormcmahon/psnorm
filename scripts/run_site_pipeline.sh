#!/bin/bash
# The full PlanetScope pipeline for one site, with the settings of the final
# Philadelphia run: duplicate check, summer-solstice composites,
# georegistration, radiometric normalization, composite swaps, tree sampling
# and the wide tree-reflectance table.
#
# Edit the settings marked ★ (or set them in the environment), then run from
# anywhere:
#     bash scripts/run_site_pipeline.sh            # every step
#     bash scripts/run_site_pipeline.sh 3          # resume at step 3
# Every step can be rerun after an interruption and continues where it
# stopped. Run with the psnorm environment active (conda activate psnorm).
#
# Steps:
#   0  remove_duplicate_scenes.py    report duplicate scenes (DEDUP_APPLY=1 deletes them)
#   1  build_solstice_composite_reference.py
#   2  register_to_solstice_composites.py   (affine + TPS, acceptance gate)
#   3  run_composite_reference_pipeline.py  (normalization against each year's composite)
#      compare_composite_years.py    adjacent years' composites at their shared invariant pixels;
#                                    flags a year to swap (log: logs/3_compare_years.log)
#   3b run_composite_swap_normalization.py  (only with SWAPS: years whose composite is unusable,
#                                            e.g. smoke in June 2023, against another year's)
#   4  sample_tree_points.py         slim parquet in genus=<g>/tree_group=<n> folders
#   5  sample_and_filter_trees.py    wide table: one row per tree and clear scene
#   6  validate_reflectance_dataset.py  summary report and NDVI gaps (point_samples/*_validation/)
#
# Before step 3b, check logs/3_compare_years.log (a year marked "<- check") and each
# invariant_targets_composite_reference/solstice_<year>/summary.md: a year
# where most scenes fall back to the identity correction needs a swap (SWAPS="2023=2024", or several:
# "2023=2024,2021=2022"). The swap is read by step 4, so set SWAPS before running step 4.
set -euo pipefail

# ---- ★ site settings --------------------------------------------------------
ROOT=${ROOT:-/path/to/site}                 # ★ site folder; raw scenes in $ROOT/raw/<SITE>4b|8b/<period>/
SITE=${SITE:-site}                          # ★ product-name prefix of those raw folders
POINTS=${POINTS:-$ROOT/point_samples/tree_points.csv}   # ★ tree points: LON, LAT, treeid, genus
YEARS=${YEARS:-2018,2019,2020,2021,2022,2023,2024,2025,2026}   # ★ years to sample trees in
LOCAL=${LOCAL:-/fast/local/disk/psnorm_work/$SITE}  # ★ caches + staging on local disk; one folder per site
SWAPS=${SWAPS:-}                            # ★ e.g. "2023=2024" (see above); empty: no swaps
# ---- other settings ----------------------------------------------------------
W=${W:-4}                                   # workers; raise with more RAM (~2.5 GB per worker)
MEMORY_GB=${MEMORY_GB:-10.0}                # registration's memory budget
NORM_WORKERS=${NORM_WORKERS:-$W}            # normalization workers (Philadelphia used 3 for the 8-band years)
MIN_FIT_PIXELS=${MIN_FIT_PIXELS:-500}
ACCEPT_MIN_RANSAC_INLIERS=${ACCEPT_MIN_RANSAC_INLIERS:-1000}
TREES_PER_GROUP=${TREES_PER_GROUP:-5000}
FIRST=${1:-0}

PSNORM=$(cd "$(dirname "$0")/.." && pwd)
cd "$PSNORM"
mkdir -p "$LOCAL" "$ROOT/run_state" "$ROOT/point_samples" "$ROOT/logs"
NORM=$ROOT/invariant_targets_composite_reference
SLIM=$ROOT/point_samples/all_trees_sampled_slim

run() {   # run <step> <name> <command...>: skipped before FIRST, logged to $ROOT/logs/<name>.log
    local n=$1 name=$2; shift 2
    if [ "$n" \< "$FIRST" ]; then echo "skip $name"; return 0; fi
    echo "$(date '+%F %T') START $name"
    "$@" 2>&1 | tee "$ROOT/logs/$name.log"
    echo "$(date '+%F %T') END $name"
}

run 0 0_duplicates python -W ignore scripts/remove_duplicate_scenes.py "$ROOT/raw" \
    $([ "${DEDUP_APPLY:-0}" = 1 ] && echo --apply) --log "$ROOT/run_state/removed_duplicate_scenes.csv"

run 1 1_composites python -W ignore scripts/build_solstice_composite_reference.py \
    --raw-root "$ROOT/raw" --product-name "$SITE" \
    --output-dir "$ROOT/summer_solstice_composites" --prefix solstice --window-days 14 --workers 2

run 2 2_registration python -W ignore scripts/register_to_solstice_composites.py \
    --raw-root "$ROOT/raw" --product-name "$SITE" \
    --composite-dir "$ROOT/summer_solstice_composites" \
    --output-dir "$ROOT/affine_transform" --registration-warp-model affine \
    --also-warp-model tps --also-output-dir "$ROOT/tps_transform" \
    --registration-reference-cache-dir "$LOCAL/reference_cache" --registration-reference-cache-compression NONE \
    --accept-bands red,nir --accept-max-abs-log-scale 0.005 --accept-min-ransac-inliers "$ACCEPT_MIN_RANSAC_INLIERS" \
    --save-registered accepted \
    --workers "$W" --max-workers "$W" --memory-budget-gb "$MEMORY_GB" \
    --task-cache "$ROOT/run_state/register_tasks.json" --staging-dir "$LOCAL/registration_staging"

NORM_ARGS=(--input "$ROOT/raw" --composite-dir "$ROOT/summer_solstice_composites"
    --composite-cache-dir "$LOCAL/normalization_cache"
    --preferred-imagery-manifest "$ROOT/affine_transform/preferred_imagery.csv"
    --no-omnicloudmask --device cpu --resume validate --workers "$NORM_WORKERS" --min-fit-pixels "$MIN_FIT_PIXELS")

run 3 3_normalization python -W ignore scripts/run_composite_reference_pipeline.py "${NORM_ARGS[@]}" \
    --output "$NORM"

run 3 3_compare_years python -W ignore scripts/compare_composite_years.py \
    --normalization-dir "$NORM" --composite-dir "$ROOT/summer_solstice_composites"

GROUP_DIR=()
if [ -n "$SWAPS" ]; then
    run 3 3b_swaps python -W ignore scripts/run_composite_swap_normalization.py "${NORM_ARGS[@]}" \
        --normalization-dir "$NORM" --swap "$SWAPS"
    for pair in ${SWAPS//,/ }; do
        GROUP_DIR+=(--group-dir "solstice_${pair%%=*}=solstice_${pair%%=*}_vs_${pair##*=}")
    done
fi

run 4 4_tree_samples python -W ignore scripts/sample_tree_points.py \
    --points "$POINTS" --id-field treeid --extra-fields genus \
    --years "$YEARS" --months 1,2,3,4,5,6,7,8,9,10,11,12 \
    --task-cache "$ROOT/run_state/register_tasks.json" \
    --affine-dir "$ROOT/affine_transform" --tps-dir "$ROOT/tps_transform" \
    --normalization-dir "$NORM" "${GROUP_DIR[@]}" \
    --norm-quality-cache "$LOCAL/norm_quality_cache" \
    --format parquet --partition-by genus,tree_group --trees-per-group "$TREES_PER_GROUP" \
    --buckets 512 --flush-rows 4000000 --layout slim \
    --staging-dir "$LOCAL/tree_samples_staging" --workers "$W" \
    --output "$SLIM"

run 5 5_tree_reflectance python -W ignore scripts/sample_and_filter_trees.py \
    --input "$SLIM" --output "$ROOT/point_samples/all_trees_sampled_reflectance" \
    --trees-per-group "$TREES_PER_GROUP" --resume

run 6 6_validation python -W ignore scripts/validate_reflectance_dataset.py \
    --input "$ROOT/point_samples/all_trees_sampled_reflectance" --scene-bands "$SLIM/_scene_bands.parquet"

echo "$(date '+%F %T') DONE"
