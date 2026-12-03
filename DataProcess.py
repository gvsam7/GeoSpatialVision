"""
Author: Georgios Voulgaris
Date: 20/11/2025
Version: 7
Description: This script automates the extraction of tree crown patches from multiple aerial UAV orthomosaics using
             corresponding shapefiles of labelled tree crowns. It ensures symbolic alignment and geospatial integrity
             by dynamically handling pixel resolution and tagging metadata with source raster information.

             Key features:
                - Resolution-aware patch extraction using raster transform.
                - Raster-first 128×128 tiling.
                - Keep only tiles with crown coverage ≥ coverage_min.
                - Discards empty or partially empty tiles based on valid data within each crown footprint.
                - Species-specific folder organisation for classifier training.
                - Unified GeoJSON metadata export with source and pixel size tags.
                - Optional extraction of unlabelled tiles: tiles without intersecting crowns or with insufficient coverage can be saved
                  into a dedicated “unlabelled_test” folder.
                - Unlabelled tiles are also recorded in the GeoJSON metadata (with species="unlabelled") for seamless viewing and filtering
                  in GIS software such as QGIS.
"""

import os
import rasterio
import geopandas as gpd
import numpy as np
import cv2
from shapely.geometry import box, mapping
from shapely.validation import make_valid
import json
from affine import Affine
from math import floor
from rasterio.features import rasterize
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm


# Input orthomosaic and crown shapefile configuration
orthomosaic_configs = [
    {
        "raster": "Whole_woods_24_matching_extent.tif",
        "shapefile": "Training_26_02_02/All_crowns_2025_overlaps_erased3_dissolve2_expanded.shp"
    }
]

# Parameters
fixed_patch_size = 128
min_patch_fraction = 1.0
coverage_min = 0.8
output_folder = "Whole_woods_24_matching_extent"
metadata_output = "Whole_woods_24_matching_extent_metadata_erased3_dissolve2.geojson"

min_crown_valid_fraction = 0.10
PNG_WORKERS = max(2, min(16, os.cpu_count() or 4))
png_writer = ThreadPoolExecutor(max_workers=PNG_WORKERS)

# PNG compression: 0 = fastest (largest files), 9 = slowest (smallest files)
png_params = [cv2.IMWRITE_PNG_COMPRESSION, 0]  # lossless, fast

os.makedirs(output_folder, exist_ok=True)

resp = input("Do you want to save unlabelled tiles? (y/n): ").strip().lower()
save_unlabelled = resp in ["y", "yes"]
if save_unlabelled:
    print("[INFO] Unlabelled tiles WILL be saved!")
else:
    print("[INFO] Unlabelled tiles will NOT be saved!")
if save_unlabelled:
    test_output_folder = os.path.join(output_folder, "unlabelled_test")
    os.makedirs(test_output_folder, exist_ok=True)

metadata = []
saved_unlabelled_count = 0
saved_labelled_count = 0


def get_patch_transform(global_transform, x_offset, y_offset):
    return global_transform * Affine.translation(x_offset, y_offset)


def record_metadata(filename, patch_height, patch_width, transform, x_offset, y_offset, species, source_tag, pixel_size):
    local_transform = get_patch_transform(transform, x_offset, y_offset)
    bbox = rasterio.transform.array_bounds(patch_height, patch_width, local_transform)
    xmin, ymin, xmax, ymax = bbox
    geometry = box(xmin, ymin, xmax, ymax)
    metadata.append({
        "filename": os.path.basename(filename),
        "species": species,
        "source": source_tag,
        "pixel_size": pixel_size,
        "geometry": mapping(geometry)
    })


# ----------------------------
# MAIN
# ----------------------------
for config in orthomosaic_configs:
    orthomosaic_path = config["raster"]
    shapefile_path = config["shapefile"]
    source_tag = os.path.splitext(os.path.basename(orthomosaic_path))[0]

    with rasterio.open(orthomosaic_path) as src:
        print(f"NODATA value for {orthomosaic_path}: {src.nodata}")
        pixel_size_x, pixel_size_y = src.res
        assert abs(pixel_size_x - pixel_size_y) < 1e-6, f"Non-square pixels in {source_tag}"
        pixel_size = pixel_size_x
        crs = src.crs

        tree_crowns = gpd.read_file(shapefile_path).to_crs(crs)

        def _fix_geom(g):
            if g is None or g.is_empty:
                return g
            try:
                return g if g.is_valid else make_valid(g)
            except Exception:
                return g if g.is_valid else g.buffer(0)

        tree_crowns["geometry"] = tree_crowns["geometry"].apply(_fix_geom)

        # Filter to only crowns that intersect this raster's bounds
        raster_bbox = box(*src.bounds)
        tree_crowns = tree_crowns[tree_crowns.intersects(raster_bbox)].copy()

        print(f"Raster: {orthomosaic_path}")
        print(f"Raster bounds: {src.bounds}")
        print(f"Shapefile bounds (after reprojection): {tree_crowns.total_bounds}")
        print(f"Number of crowns: {len(tree_crowns)}")

        # ---------- BLOCK-BASED processing (drop-in replacement) ----------
        sidx = tree_crowns.sindex
        H, W = src.height, src.width
        nrows = floor(H / fixed_patch_size)
        ncols = floor(W / fixed_patch_size)
        eps = 0.5 * pixel_size

        # Trackers
        processed_tiles = set()  # (tile_row, tile_col) processed
        tile_has_crown = np.zeros((nrows, ncols), dtype=bool)

        rt = src.transform

        # Using tqdm to monitor progress
        total_tiles = nrows * ncols
        progress_bar = tqdm(total=total_tiles, desc="Processing tiles", unit="tile")

        # Helper to always mark processed + update progress exactly once
        def mark_processed(ti, tj):
            if (ti, tj) not in processed_tiles:
                processed_tiles.add((ti, tj))
                progress_bar.update(1)

        # Iterate raster internal blocks (fast sequential reads)
        for _, block_win in src.block_windows(1):  # iterate block windows for band 1
            try:
                block = src.read(window=block_win, masked=True)  # shape: (bands, bh, bw)
            except Exception:
                continue
            if block.shape[0] < 3:
                continue

            row_off = int(block_win.row_off)
            col_off = int(block_win.col_off)
            block_h = int(block.shape[1])
            block_w = int(block.shape[2])

            # Tile ranges overlapping this block
            tile_i0 = max(0, row_off // fixed_patch_size)
            tile_i1 = min(nrows - 1, (row_off + block_h - 1) // fixed_patch_size)
            tile_j0 = max(0, col_off // fixed_patch_size)
            tile_j1 = min(ncols - 1, (col_off + block_w - 1) // fixed_patch_size)

            for ti in range(tile_i0, tile_i1 + 1):
                for tj in range(tile_j0, tile_j1 + 1):
                    if (ti, tj) in processed_tiles:
                        continue

                    # Global pixel offsets for this tile
                    tile_row_off = ti * fixed_patch_size
                    tile_col_off = tj * fixed_patch_size

                    # Overlap of tile with block (in block-local coords)
                    r0 = max(0, tile_row_off - row_off)
                    c0 = max(0, tile_col_off - col_off)
                    r1 = min(block_h, r0 + fixed_patch_size)
                    c1 = min(block_w, c0 + fixed_patch_size)

                    if r0 >= r1 or c0 >= c1:
                        # No overlap (shouldn't happen) -> mark processed and skip
                        processed_tiles.add((ti, tj))
                        continue

                    # Create masked patch of tile size, copy overlapped data into it
                    patch = np.ma.masked_all((block.shape[0], fixed_patch_size, fixed_patch_size), dtype=block.dtype)
                    dst_r0 = max(0, row_off - tile_row_off)
                    dst_c0 = max(0, col_off - tile_col_off)
                    try:
                        patch[:, dst_r0:dst_r0 + (r1 - r0), dst_c0:dst_c0 + (c1 - c0)] = block[:, r0:r1, c0:c1]
                    except Exception:
                        processed_tiles.add((ti, tj))
                        continue

                    # Quick valid check (same as original)
                    valid_mask = (~patch[:3].mask).all(axis=0)
                    global_valid_fraction = float(valid_mask.mean())
                    if global_valid_fraction < min_crown_valid_fraction:
                        processed_tiles.add((ti, tj))
                        tile_has_crown[ti, tj] = False
                        continue

                    # Compute tile polygon in world coords
                    local_transform = get_patch_transform(src.transform, tile_col_off, tile_row_off)
                    xmin, ymin, xmax, ymax = rasterio.transform.array_bounds(fixed_patch_size, fixed_patch_size,
                                                                             local_transform)
                    tile_poly = box(xmin, ymin, xmax, ymax).buffer(-eps)
                    tile_area = tile_poly.area
                    if tile_area <= 0:
                        processed_tiles.add((ti, tj))
                        tile_has_crown[ti, tj] = False
                        continue

                    # Check crowns via spatial index
                    cand_idx = list(sidx.intersection(tile_poly.bounds))
                    if not cand_idx:
                        # Unlabelled tile
                        if save_unlabelled:
                            # Preserve original behaviour: only save fully-valid tiles
                            if valid_mask.all():
                                img = np.asarray(patch[:3].filled(0))
                                img = np.moveaxis(img, 0, -1)
                                if img.dtype != np.uint8:
                                    img = np.clip(img, 0, 255).astype(np.uint8)
                                filename = os.path.join(test_output_folder, f"{source_tag}_unlabelled_r{ti}_c{tj}.png")
                                png_writer.submit(cv2.imwrite, filename, img, png_params)
                                saved_unlabelled_count += 1
                                record_metadata(filename, fixed_patch_size, fixed_patch_size, src.transform,
                                                tj * fixed_patch_size, ti * fixed_patch_size, "unlabelled", source_tag,
                                                pixel_size)
                        # Processed_tiles.add((ti, tj))
                        mark_processed(ti, tj)
                        tile_has_crown[ti, tj] = False
                        continue

                    # There are candidate crowns — compute best coverage
                    sub = tree_crowns.iloc[cand_idx]
                    best_idx = None
                    best_cov = 0.0
                    for sub_ridx, row in sub.iterrows():
                        g = row.geometry
                        if g is None or g.is_empty:
                            continue
                        if coverage_min >= 1.0:
                            try:
                                cov = 1.0 if g.covers(tile_poly) else 0.0
                            except Exception:
                                try:
                                    g2 = make_valid(g)
                                except Exception:
                                    g2 = g.buffer(0)
                                cov = 1.0 if (g2.is_valid and g2.covers(tile_poly)) else 0.0
                        else:
                            try:
                                inter_area = g.intersection(tile_poly).area
                            except Exception:
                                try:
                                    g2 = make_valid(g)
                                except Exception:
                                    g2 = g.buffer(0)
                                try:
                                    inter_area = g2.intersection(tile_poly).area
                                except Exception:
                                    continue
                            cov = inter_area / tile_area if inter_area > 0 else 0.0

                        if cov > best_cov:
                            best_cov = cov
                            best_idx = sub_ridx

                    if best_idx is None or best_cov < coverage_min:
                        # Treat as unlabelled (insufficient coverage)
                        if save_unlabelled and valid_mask.all():
                            img = patch[:3].filled(0)
                            img = np.moveaxis(img, 0, -1)
                            if img.dtype != np.uint8:
                                img = np.clip(img, 0, 255).astype(np.uint8)
                            filename = os.path.join(test_output_folder, f"{source_tag}_unlabelled_r{ti}_c{tj}.png")
                            png_writer.submit(cv2.imwrite, filename, img, png_params)
                            saved_unlabelled_count += 1
                            record_metadata(filename, fixed_patch_size, fixed_patch_size, src.transform,
                                            tj * fixed_patch_size, ti * fixed_patch_size, "unlabelled", source_tag,
                                            pixel_size)
                        # Processed_tiles.add((ti, tj))
                        mark_processed(ti, tj)
                        tile_has_crown[ti, tj] = False
                        continue

                    # Labelled tile: validate crown pixels and save
                    row = tree_crowns.loc[best_idx]
                    species = (str(row.get("Species", "") or "unknown").strip().lower().replace("/", "_") or "unknown")

                    crown_geom = row.geometry.intersection(tile_poly)
                    if crown_geom.is_empty:
                        # Processed_tiles.add((ti, tj))
                        mark_processed(ti, tj)
                        tile_has_crown[ti, tj] = True
                        continue

                    crown_local_transform = get_patch_transform(src.transform, tj * fixed_patch_size,
                                                                ti * fixed_patch_size)
                    crown_mask = rasterize([(mapping(crown_geom), 1)],
                                           out_shape=(fixed_patch_size, fixed_patch_size),
                                           transform=crown_local_transform,
                                           fill=0, dtype="uint8").astype(bool)
                    n_crown_pixels = int(crown_mask.sum())
                    if n_crown_pixels == 0:
                        if global_valid_fraction < min_crown_valid_fraction:
                            mark_processed(ti, tj)
                            tile_has_crown[ti, tj] = True
                            continue
                    else:
                        crown_valid_pixels = int((valid_mask & crown_mask).sum())
                        crown_valid_fraction = crown_valid_pixels / n_crown_pixels
                        if crown_valid_fraction < min_crown_valid_fraction:
                            mark_processed(ti, tj)
                            tile_has_crown[ti, tj] = True
                            continue

                    # Save labelled patch (preserve original naming/format)
                    species_folder = os.path.join(output_folder, species)
                    os.makedirs(species_folder, exist_ok=True)
                    filename = os.path.join(species_folder, f"{source_tag}_{species}_{int(best_idx)}_r{ti}_c{tj}.png")

                    img = patch[:3].filled(0)
                    img = np.moveaxis(img, 0, -1)
                    if img.dtype != np.uint8:
                        img = np.clip(img, 0, 255).astype(np.uint8)
                    png_writer.submit(cv2.imwrite, filename, img, png_params)
                    saved_labelled_count += 1
                    record_metadata(filename, fixed_patch_size, fixed_patch_size, src.transform, tj * fixed_patch_size,
                                    ti * fixed_patch_size, species, source_tag, pixel_size)

                    # Processed_tiles.add((ti, tj))
                    mark_processed(ti, tj)
                    tile_has_crown[ti, tj] = True

        # Close the progress bar after finishing all tiles
        progress_bar.close()
        # ---------- End block-based processing ----------
# Wait for all pending PNG writes to complete
png_writer.shutdown(wait=True)

# Export metadata geojson (unchanged)
geojson = {
    "type": "FeatureCollection",
    "crs": {
        "type": "name",
        "properties": {"name": str(crs)}
    },
    "features": [
        {
            "type": "Feature",
            "properties": {
                "filename": m["filename"],
                "species": m["species"],
                "source": m["source"],
                "pixel_size": m["pixel_size"]
            },
            "geometry": m["geometry"]
        } for m in metadata
    ]
}
with open(metadata_output, "w") as f:
    json.dump(geojson, f)

print("Dataset extraction completed successfully across all orthomosaics!")

# Audit: check metadata vs image folder (unchanged)
metadata_filenames = set(os.path.basename(m["filename"]) for m in metadata)
dataset_files = set()
for root, _, files in os.walk(output_folder):
    for f in files:
        if f.lower().endswith(".png"):
            dataset_files.add(f)

missing_in_folder = metadata_filenames - dataset_files
extra_in_folder = dataset_files - metadata_filenames
matched = metadata_filenames & dataset_files

print(f"Metadata vs Folder Audit")
print(f"Matching files: {len(matched)}")
print(f"Metadata entries missing in folder: {len(missing_in_folder)}")
print(f"Files in folder not referenced in metadata: {len(extra_in_folder)}")
print(f"Saved labelled tiles: {saved_labelled_count}")
print(f"Saved unlabelled/test tiles: {saved_unlabelled_count}")
if missing_in_folder:
    print("Example missing in folder:", list(missing_in_folder)[:3])
if extra_in_folder:
    print("Example extra in folder:", list(extra_in_folder)[:3])
