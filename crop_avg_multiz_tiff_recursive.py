#!/usr/bin/env python3
"""Recursively crop avg_z*mm_float32 TIFFs into one multi-page TIFF per folder.

For each folder containing avg_z-labelled float32 TIFFs, this script:
  1. uses avg_z005mm_float32.tiff as the reference image,
  2. finds the brightest finite pixel in that reference,
  3. crops every avg_z*mm_float32.tif[f] in the same folder to 128x128
     using exactly the same center, and
  4. saves <foldername>_multi_z_cropped_128x128.tiff and a CSV index.

Run:
    python crop_avg_multiz_tiff_recursive.py "C:\\Users\\lab\\Documents\\Data\\2026-10-21_PSF-L1509-flip"

Dependencies:
    pip install numpy tifffile
"""
from __future__ import annotations

import csv
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile

# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-10-21_PSF-L1509-flip")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-16_PSF-L1509-multi")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-18_PSF-AC254-150-B-ML")
ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-24_CollimatedSource")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-25_Pinhole10um")
CROP_SIZE = 128
REFERENCE_Z_MM = 5.0
REFERENCE_NAME = "avg_z005mm_float32.tiff"
DARK_IMAGE = "average_image_float32.tiff"
OUTPUT_TIFF_SUFFIX = "multi_z_cropped_bgsub_128x128.tiff"
OUTPUT_CSV_SUFFIX = "multi_z_cropped_bgsub_128x128_index.csv"

# IMPORTANT: these are averaged files, so the filename pattern begins with avg_z.
# Accepts avg_z000mm_float32.tiff, avg_z005.0mm_float32.tif,
# avg_z095p0mm_float32.tiff, and upper/lower-case variants.
NAME_RE = re.compile(
    r"^avg_z(?P<z>[+-]?\d+(?:[p.]\d+)?)mm_float32\.tiff?$",
    re.IGNORECASE,
)


def parse_z(path: Path) -> float | None:
    match = NAME_RE.match(path.name)
    if not match:
        return None
    return float(match.group("z").replace("p", ".").replace("P", "."))


def read_tiff(path: Path) -> np.ndarray:
    image = np.asarray(tifffile.imread(path))
    if image.ndim != 2:
        raise ValueError(f"Expected 2-D grayscale TIFF: {path} (shape={image.shape})")
    return image.astype(np.float32, copy=False)


def find_peak(image: np.ndarray) -> tuple[int, int]:
    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError("Reference image contains no finite pixels")
    safe = np.where(finite, image, -np.inf)
    y, x = np.unravel_index(int(np.argmax(safe)), safe.shape)
    return int(y), int(x)


def crop_centered(image: np.ndarray, cy: int, cx: int, size: int):
    half = size // 2
    y0, x0 = cy - half, cx - half
    y1, x1 = y0 + size, x0 + size
    height, width = image.shape

    sy0, sy1 = max(0, y0), min(height, y1)
    sx0, sx1 = max(0, x0), min(width, x1)
    result = np.zeros((size, size), dtype=np.float32)

    if sy0 < sy1 and sx0 < sx1:
        dy0, dx0 = sy0 - y0, sx0 - x0
        dy1 = dy0 + (sy1 - sy0)
        dx1 = dx0 + (sx1 - sx0)
        result[dy0:dy1, dx0:dx1] = image[sy0:sy1, sx0:sx1]

    padded = y0 < 0 or x0 < 0 or y1 > height or x1 > width
    return result, padded


def get_reference(folder: Path) -> Path | None:
    # Exact expected filename first.
    try:
        for path in folder.iterdir():
            if path.is_file() and path.name.casefold() == REFERENCE_NAME.casefold():
                return path
    except OSError as exc:
        print(f"Cannot inspect folder {folder}: {exc}")
        return None

    # Accept other equivalent numeric spellings/extensions representing z=5 mm.
    matches: list[Path] = []
    for path in folder.iterdir():
        if not path.is_file():
            continue
        z = parse_z(path)
        if z is not None and abs(z - REFERENCE_Z_MM) < 1e-9:
            matches.append(path)
    return sorted(matches, key=lambda p: p.name.casefold())[0] if matches else None


def process_folder(folder: Path, group: list[tuple[float, Path]]) -> bool:
    reference_path = get_reference(folder)
    if reference_path is None:
        return False

    try:
        reference = read_tiff(reference_path)
        center_y, center_x = find_peak(reference)
    except Exception as exc:
        print(f"ERROR reading reference {reference_path}: {exc}")
        return False

    group = sorted(group, key=lambda item: (item[0], item[1].name.casefold()))
    crops: list[np.ndarray] = []
    rows: list[dict] = []
    padded_count = 0

    # dark_image = read_tiff(folder.joinpath(DARK_IMAGE))
    dark_image = read_tiff(Path(str(reference_path).replace(REFERENCE_NAME,"dark/" + DARK_IMAGE)))
    dark_image = None

    for z_value, path in group:
        try:
            if dark_image is not None: 
                image = read_tiff(path) - dark_image
                print('Substraction of dark image.')
                print(dark_image)
            else: 
                image = read_tiff(path)
        except Exception as exc:
            print(f"Skipping unreadable image {path}: {exc}")
            continue

        if image.shape != reference.shape:
            print(f"Skipping shape mismatch: {path.name} {image.shape}; reference {reference.shape}")
            continue

        crop, padded = crop_centered(image, center_y, center_x, CROP_SIZE)
        padded_count += int(padded)
        crops.append(crop)
        rows.append({
            "page_index_zero_based": len(crops) - 1,
            "source_filename": path.name,
            "z_label_mm": z_value,
            "reference_filename": reference_path.name,
            "crop_center_x_pixel": center_x,
            "crop_center_y_pixel": center_y,
            "crop_size_pixels": CROP_SIZE,
        })

    if not crops:
        print(f"No usable average z-images in {folder}")
        return False

    stack = np.stack(crops, axis=0).astype(np.float32, copy=False)
    output_tiff = folder / f"{folder.name}_{OUTPUT_TIFF_SUFFIX}"
    output_csv = folder / f"{folder.name}_{OUTPUT_CSV_SUFFIX}"

    tifffile.imwrite(
        output_tiff,
        stack,
        photometric="minisblack",
        metadata={
            "axes": "ZYX",
            "reference_image": reference_path.name,
            "crop_size_pixels": CROP_SIZE,
            "crop_center_x_pixel": center_x,
            "crop_center_y_pixel": center_y,
            "z_labels_mm": [row["z_label_mm"] for row in rows],
        },
    )

    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nFolder: {folder}")
    print(f"  reference: {reference_path.name} (peak x={center_x}, y={center_y})")
    print(f"  average z-images: {len(crops)}; stack shape: {stack.shape}; dtype: {stack.dtype}")
    print(f"  saved TIFF: {output_tiff.name}")
    print(f"  saved index: {output_csv.name}")
    if padded_count:
        warnings.warn(
            f"{padded_count} crop(s) crossed image boundaries in {folder}; outside pixels were zero-filled."
        )
    return True


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT_DIR
    if not root.is_dir():
        print(f"Root folder does not exist: {root}")
        return 2

    all_files = [path for path in root.rglob("*") if path.is_file()]
    parsed = [(z, path) for path in all_files if (z := parse_z(path)) is not None]
    groups: dict[Path, list[tuple[float, Path]]] = defaultdict(list)
    for z_value, path in parsed:
        groups[path.parent].append((z_value, path))

    print(f"Root folder: {root}")
    print(f"Recursive file scan: {len(all_files)} files")
    print(
        f"Found {len(parsed)} TIFF file(s) matching avg_z*mm_float32.tif[f] "
        f"across {len(groups)} folder(s)."
    )

    processed = 0
    for folder in sorted(groups, key=lambda p: str(p).casefold()):
        if process_folder(folder, groups[folder]):
            processed += 1

    if processed == 0:
        print("\nNo folders were processed.")
        if not parsed:
            print("No files matched avg_z*mm_float32.tiff.")
            examples = [
                path for path in all_files
                if "float32" in path.name.casefold()
                and path.suffix.casefold() in {".tif", ".tiff"}
            ]
            if examples:
                print("Float32 TIFF filename examples found:")
                for path in examples[:30]:
                    print(f"  {path.relative_to(root)}")
        else:
            print(f"Found average z-images, but no matching {REFERENCE_NAME} (or equivalent z=5 spelling) in their folders.")

    print(f"\nDone. Processed {processed} folder(s).")
    return 0 if processed else 1


if __name__ == "__main__":
    raise SystemExit(main())
