"""Copy average images from zNNNmm folders into their parent folder.

Example:
    ROOT_DIR/measurement_A/z000mm/average_image.tiff
        -> ROOT_DIR/measurement_A/z000mm.tiff
    ROOT_DIR/measurement_A/z000mm/average_image_float32.tiff
        -> ROOT_DIR/measurement_A/z000mm_float32.tiff

Edit ROOT_DIR before running. Existing destination files are overwritten.
"""
from pathlib import Path
import re
import shutil

# -------- EDIT THIS PATH --------
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-10-21_PSF-L1509-flip")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-16_PSF-L1509-multi")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-18_PSF-AC254-150-B-ML")
ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-24_CollimatedSource")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Data\2026-11-25_Pinhole10um")

# --------------------------------

Z_FOLDER_PATTERN = re.compile(r"^z\d+mm$", re.IGNORECASE)
# Z_FOLDER_PATTERN = re.compile(r"dark", re.IGNORECASE)

# Source name -> suffix used for the copied output name.
FILES_TO_COPY = {
    "average_image.tiff": "",
    "average_image_float32.tiff": "_float32",
}


def main() -> None:
    if not ROOT_DIR.exists() or not ROOT_DIR.is_dir():
        raise NotADirectoryError(
            f"ROOT_DIR does not exist or is not a folder: {ROOT_DIR}"
        )

    z_folders = sorted(
        path for path in ROOT_DIR.rglob("*")
        if path.is_dir() and Z_FOLDER_PATTERN.fullmatch(path.name)
    )

    if not z_folders:
        print(f"No folders named z000mm, z001mm, etc. found under: {ROOT_DIR}")
        return

    copied = 0
    missing = 0

    for z_folder in z_folders[:]:
        parent_folder = z_folder.parent

        for source_name, suffix in FILES_TO_COPY.items():
            source = z_folder / source_name
            if not source.is_file():
                print(f"[SKIP] Average image not found: {source}")
                missing += 1
                continue

            destination = parent_folder / f"avg_{z_folder.name}{suffix}.tiff"
            try:
                shutil.copy2(source, destination)
            except OSError as exc:
                print(f"[ERROR] Could not copy {source} -> {destination}: {exc}")
                continue

            print(f"[OK] {source} -> {destination}")
            copied += 1

    print(f"\nFinished. Copied {copied} file(s); missing source files: {missing}.")
    print("If a destination file already existed, it was overwritten.")


if __name__ == "__main__":
    main()
