# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 11:28:07 2026

@author: lab
"""

from pathlib import Path
import shutil
import re

# Main directory
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_CurvedToPinhole-dist305mm\PYTHON_SCRIPT")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_AC254-150-B-ML_CurvedToSource-distCollim")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_LBF254-150-B_CurvedToSource-distCollim")
# ROOT_DIR = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_LA1509-A-ML_CurvedToSource-distCollimated")
ROOT_DIR = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_LA1509-A-ML_CurvedToSource-distCollimated-bis")

# File to search for
TARGET_FILENAME = "measured_fit_residual_montage.png"

# Find all matching files recursively
files_found = ROOT_DIR.rglob(TARGET_FILENAME)

copied_count = 0

for source_file in files_found:

    # Get the name of the directory containing the file
    folder_name = source_file.parent.name

    # Extract timestamp, e.g. 2026-11-19_11-20-13
    match = re.search(
        r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}",
        folder_name
    )

    if match is None:
        print(f"Skipping (no timestamp): {source_file}")
        continue

    timestamp = match.group(0)

    # Create destination filename
    destination_name = f"measured_fit_residual_montage_{timestamp}.png"
    destination_file = ROOT_DIR / destination_name

    # Copy file
    shutil.copy2(source_file, destination_file)

    copied_count += 1

    print(f"Copied: {source_file}")
    print(f"    -> {destination_file.name}")

print("\n================================")
print(f"Finished. Copied {copied_count} files.")
print("================================")