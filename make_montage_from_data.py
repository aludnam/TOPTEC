# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 09:45:52 2026

@author: lab
"""

from pathlib import Path
import tifffile
import matplotlib.pyplot as plt

# Main folder containing all subfolders
main_folder = Path(r"C:\Users\lab\Documents\Data\2026-11-24_CollimatedSource")
# main_folder = Path(r"C:\Users\lab\Documents\Data\2026-11-25_Pinhole10um")

# Find all matching TIFF files in subfolders
for tiff_file in main_folder.rglob("*128x128.tiff"):

    # Read the multi-frame TIFF
    images = tifffile.imread(tiff_file)

    # Create figure with 1 row and 11 columns
    fig, axes = plt.subplots(1, 11, figsize=(16, 2))

    # Display each frame
    for i, ax in enumerate(axes):
        ax.imshow(images[i], cmap="inferno")
        ax.axis("off")

    # Use filename as figure title
    fig.suptitle(tiff_file.name, fontsize=12)

    # Compact layout
    plt.tight_layout()

    # Save PNG in the same subfolder
    output_file = tiff_file.parent.parent / ("montage_" + tiff_file.stem + ".png")

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_file}")

print("All figures generated!")