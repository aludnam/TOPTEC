from pathlib import Path
import re
import cv2
import numpy as np

# -------- EDIT THIS PATH --------
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-10-21_PSF-L1509-flip")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-16_PSF-L1509-multi")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-18_PSF-AC254-150-B-ML")
ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-24_CollimatedSource")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-25_Pinhole10um")
# --------------------------------

# Image formats to include in each z-folder
# IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg"}
IMAGE_EXTENSIONS = {".tif", ".tiff"}
Z_FOLDER_PATTERN = re.compile(r"^z\d+mm$", re.IGNORECASE)
# Z_FOLDER_PATTERN = re.compile(r"dark", re.IGNORECASE)

# Output files are explicitly excluded, so rerunning the script won't
# accidentally average the previous average back into the result.
OUTPUT_NAMES = {
    "average_image.tiff",
    "average_image_float32.tiff",
}


def main():
    if not ROOT_DIR.exists() or not ROOT_DIR.is_dir():
        raise NotADirectoryError(f"ROOT_DIR does not exist or is not a folder: {ROOT_DIR}")

    z_folders = sorted(
        p for p in ROOT_DIR.rglob("*")
        if p.is_dir() and Z_FOLDER_PATTERN.fullmatch(p.name)
    )

    if not z_folders:
        print(f"No folders named z000mm, z001mm, etc. found under: {ROOT_DIR}")
        return

    processed = 0
    for folder in z_folders:
        image_paths = sorted(
            p for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
            and p.name.lower() not in OUTPUT_NAMES
            and not p.stem.lower().startswith(("average_image", "mean_image"))
        )

        if not image_paths:
            print(f"[SKIP] No source images in: {folder}")
            continue

        accumulator = None
        reference_shape = None
        reference_dtype = None
        count = 0
        skipped = 0

        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                print(f"[WARN] Could not read: {image_path}")
                skipped += 1
                continue

            if reference_shape is None:
                reference_shape = image.shape
                reference_dtype = image.dtype
                accumulator = np.zeros(reference_shape, dtype=np.float64)
            elif image.shape != reference_shape:
                print(
                    f"[WARN] Skipping {image_path.name}: shape {image.shape} "
                    f"does not match {reference_shape}"
                )
                skipped += 1
                continue

            # Accumulate in float64 to avoid integer overflow.
            accumulator += image.astype(np.float64)
            count += 1

        if count == 0:
            print(f"[SKIP] No readable, same-sized images in: {folder}")
            continue

        average = accumulator / count

        # Output 1: floating-point average, preserving fractional mean values.
        float_path = folder / "average_image_float32.tiff"
        ok_float = cv2.imwrite(str(float_path), average.astype(np.float32))
        if not ok_float:
            print(f"[ERROR] Could not write: {float_path}")

        # Output 2: average rounded back to the input image's data type,
        # convenient for standard camera/image viewers.
        if np.issubdtype(reference_dtype, np.integer):
            limits = np.iinfo(reference_dtype)
            average_native = np.rint(
                np.clip(average, limits.min, limits.max)
            ).astype(reference_dtype)
        else:
            average_native = average.astype(reference_dtype)

        native_path = folder / "average_image.tiff"
        ok_native = cv2.imwrite(str(native_path), average_native)
        if not ok_native:
            print(f"[ERROR] Could not write: {native_path}")

        processed += 1
        print(
            f"[OK] {folder}: averaged {count} image(s)"
            f"{f' (skipped {skipped})' if skipped else ''}\n"
            f"     {native_path}\n"
            f"     {float_path}"
        )

    print(f"\nFinished. Processed {processed} z-folder(s).")


if __name__ == "__main__":
    main()
