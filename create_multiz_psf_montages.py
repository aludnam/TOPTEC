#!/usr/bin/env python3
"""Create a 1-row montage from each cropped multi-page PSF TIFF.

Searches ROOT_DIR recursively for files whose names contain
'multi_z_cropped_128x128' and whose extension is .tif or .tiff.
Each page/frame in the input TIFF becomes one side-by-side tile.
For 11 frames of 128x128 pixels, the montage is 1408x128 pixels.

Outputs are written beside each input stack:
  <foldername>_montage_1row_11cols_float32.tiff  (raw float32 values)
  <foldername>_montage_1row_11cols.png           (linear display preview)
  <foldername>_montage_1row_11cols_log.png       (log display preview)

Usage:
  python create_multiz_psf_montages.py "C:\\Users\\lab\\Documents\\Data\\2026-10-21_PSF-L1509-flip"
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import tifffile

try:
    import cv2
except ImportError as exc:
    raise SystemExit(
        "OpenCV is required to write PNG previews. Install it with: pip install opencv-python"
    ) from exc

DEFAULT_ROOT = r"C:\Users\lab\Documents\Data\2026-10-21_PSF-L1509-flip"
INPUT_STEM_MARKER = "multi_z_cropped_128x128"


def find_input_stacks(root: Path):
    """Recursively find cropped multi-page TIFF stacks, case-insensitively."""
    results = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        if INPUT_STEM_MARKER in path.stem.lower():
            # Avoid accidentally reprocessing output TIFFs.
            if "montage_1row_" not in path.stem.lower():
                results.append(path)
    return sorted(results)


def read_stack(path: Path) -> np.ndarray:
    """Load a grayscale multi-page TIFF as (frames, height, width) float32."""
    data = np.asarray(tifffile.imread(path))

    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    elif data.ndim != 3:
        raise ValueError(
            f"Expected a 2-D image or 3-D page stack, got shape {data.shape}"
        )

    data = data.astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return data


def make_preview(montage: np.ndarray, mode: str) -> np.ndarray:
    """Convert montage to 8-bit grayscale preview using one common scale."""
    h, w = montage.shape
    border_width = max(1, min(8, h // 8, w // 8))

    # Estimate one common background from borders of the entire montage.
    border_values = np.concatenate([
        montage[:border_width, :].ravel(),
        montage[-border_width:, :].ravel(),
        montage[:, :border_width].ravel(),
        montage[:, -border_width:].ravel(),
    ])
    background = float(np.median(border_values))
    display = np.clip(montage.astype(np.float64) - background, 0, None)

    peak = float(np.max(display)) if display.size else 0.0
    if not np.isfinite(peak) or peak <= 0:
        return np.zeros(montage.shape, dtype=np.uint8)

    normalized = np.clip(display / peak, 0, 1)
    if mode == "log":
        floor = 1e-5
        logged = np.log10(np.clip(normalized, floor, 1.0))
        # Map log10 range [-5, 0] to [0, 255].
        preview = (logged + 5.0) / 5.0
    else:
        preview = normalized

    return np.round(np.clip(preview, 0, 1) * 255).astype(np.uint8)


def process_stack(path: Path, overwrite: bool = True) -> bool:
    stack = read_stack(path)
    n_frames, height, width = stack.shape

    if n_frames < 1:
        print(f"SKIP: no pages found in {path}")
        return False

    # Concatenate pages horizontally. No labels or gaps, matching the example.
    montage = np.concatenate([stack[i] for i in range(n_frames)], axis=1)

    folder_name = path.parent.name
    cols_text = f"{n_frames}cols"
    stem = f"{folder_name}_montage_1row_{cols_text}"

    out_tiff = path.parent / f"{stem}_float32.tiff"
    out_png = path.parent / f"{stem}.png"
    out_log_png = path.parent / f"{stem}_log.png"

    outputs = [out_tiff, out_png, out_log_png]
    if not overwrite and any(p.exists() for p in outputs):
        print(f"SKIP: output already exists for {path}")
        return False

    # Preserve original floating-point pixel values in the TIFF montage.
    tifffile.imwrite(
        out_tiff,
        montage.astype(np.float32, copy=False),
        photometric="minisblack",
        metadata={
            "axes": "YX",
            "source_stack": path.name,
            "number_of_frames": int(n_frames),
            "tile_height_pixels": int(height),
            "tile_width_pixels": int(width),
            "montage_layout": "1 row, frames ordered as stored in source stack",
        },
    )

    # PNG previews are for display; all frames use a shared brightness scale.
    linear_preview = make_preview(montage, mode="linear")
    log_preview = make_preview(montage, mode="log")

    if not cv2.imwrite(str(out_png), linear_preview):
        raise OSError(f"Could not write PNG: {out_png}")
    if not cv2.imwrite(str(out_log_png), log_preview):
        raise OSError(f"Could not write PNG: {out_log_png}")

    print(f"Processed: {path}")
    print(f"  Input stack: {n_frames} frame(s), each {width} x {height}")
    print(f"  Montage:     {montage.shape[1]} x {montage.shape[0]} pixels")
    print(f"  Float TIFF:  {out_tiff.name}")
    print(f"  Linear PNG:  {out_png.name}")
    print(f"  Log PNG:     {out_log_png.name}")
    if n_frames != 11:
        print(f"  NOTE: found {n_frames} frames, not 11; montage contains {n_frames} columns.")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Create a 1-row side-by-side montage from each cropped multi-page PSF TIFF."
    )
    parser.add_argument(
        "root", nargs="?", default=DEFAULT_ROOT,
        help="Root folder to scan recursively (default is your PSF data folder)."
    )
    parser.add_argument(
        "--no-overwrite", action="store_true",
        help="Skip a montage if any of its output files already exists."
    )
    args = parser.parse_args()

    root = Path(args.root).expanduser()
    if not root.is_dir():
        print(f"ERROR: root folder does not exist: {root}", file=sys.stderr)
        sys.exit(2)

    stacks = find_input_stacks(root)
    print(f"Root folder: {root}")
    print(f"Found {len(stacks)} cropped multi-page TIFF stack(s).")

    if not stacks:
        print(
            "No files matched '*multi_z_cropped_128x128*.tif[f]'. "
            "Check that the crop script has already created the multi-page TIFF stacks."
        )
        sys.exit(1)

    processed = 0
    failures = 0
    for path in stacks:
        try:
            processed += bool(process_stack(path, overwrite=not args.no_overwrite))
        except Exception as exc:
            failures += 1
            print(f"ERROR processing {path}: {exc}", file=sys.stderr)

    print(f"\nFinished. Created montages for {processed} stack(s); errors: {failures}.")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
