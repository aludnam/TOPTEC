# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 10:49:44 2026

@author: lab
"""

import csv
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\BIS_Pinhole10um_dist355mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\BIS_Pinhole10um_LA1509-A-ML_dist355mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\BIS_Pinhole10um_LA1509-A-ML_tilt5deg_dist355mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\BIS_Pinhole10um_LA1509-A-ML_dist355mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\BIS_Pinhole10um_dist355mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\Pinhole10um_dist355mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\Pinhole10um_LA1509-A-ML_dist355mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\Pinhole10um_LA1509-A-ML_dist445mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\Pinhole10um_LA1509-A-ML_dist255mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\Pinhole10um-dist445mm-bis.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\Pinhole10um-dist445mm.csv"
# filename = r"C:\Users\lab\Documents\Thorlabs\Wavefront Sensor\Data\Pinhole10um-dist255mm.csv"


filename = Path(filename)


def interpret_zernike(order, frequency):
    """
    Interpret a Zernike mode using radial order n and azimuthal
    frequency m. The exact sine/cosine orientation depends on the
    manufacturer's sign and normalization convention.
    """
    n = int(order)
    m = abs(int(frequency))

    if n == 0:
        return "Piston (constant offset)"
    if n == 1:
        return "Tilt (wavefront tip/tilt)"
    if n == 2 and m == 0:
        return "Defocus"
    if n == 2 and m == 2:
        return "Primary astigmatism"
    if n == 3 and m == 1:
        return "Primary coma"
    if n == 3 and m == 3:
        return "Trefoil"
    if n == 4 and m == 0:
        return "Primary spherical aberration"
    if n == 4 and m == 2:
        return "Secondary astigmatism"
    if n == 4 and m == 4:
        return "Quadrafoil"
    if n == 5 and m == 1:
        return "Secondary coma"
    if n == 5 and m == 3:
        return "Secondary trefoil"
    if n == 5 and m == 5:
        return "Pentafoil"
    return "Higher-order Zernike mode"


def read_csv_file(filename):
    zernike_rows = []
    x_mm = y_mm = Z = None
    zernike_unit = "unknown"

    with open(filename, "r", encoding="cp1252", newline="") as f:
        reader = csv.reader(f)

        # Rewindable line-based parsing makes it possible to read
        # both the Zernike section and the wavefront matrix.
        rows = list(reader)

    # ---- Extract Zernike coefficients ----
    in_zernike = False
    in_zernike_table = False

    for row in rows:
        cells = [cell.strip() for cell in row]

        if cells and "*** ZERNIKE FIT ***" in cells[0]:
            in_zernike = True
            continue

        if in_zernike and cells and cells[0].startswith("***"):
            break

        if in_zernike and len(cells) >= 2 and cells[0] == "Unit":
            zernike_unit = cells[1]

        if in_zernike and cells and cells[0].startswith("Index"):
            in_zernike_table = True
            continue

        if in_zernike and in_zernike_table:
            if not cells or not cells[0]:
                continue
            if len(cells) < 4:
                continue
            try:
                index = int(cells[0])
                order = int(cells[1])
                frequency = int(cells[2])
                coefficient = float(cells[3])
            except ValueError:
                continue

            zernike_rows.append({
                "Index": index,
                "Order n": order,
                "Frequency m": frequency,
                "Coefficient": coefficient,
                "Interpretation": interpret_zernike(order, frequency)
            })

    if not zernike_rows:
        raise ValueError("Could not find Zernike coefficients in the CSV.")

    # ---- Extract wavefront matrix ----
    header_index = None
    for i, row in enumerate(rows):
        if row and row[0].strip().lower() == "y / x [mm]":
            header_index = i
            break

    if header_index is None:
        raise ValueError("Could not find 'y / x [mm]' in the CSV.")

    header = [v.strip() for v in rows[header_index]]
    while header and header[-1] == "":
        header.pop()

    x_mm = np.array([float(v) for v in header[1:]])

    y_values = []
    data = []

    for row in rows[header_index + 1:]:
        row = [v.strip() for v in row]
        while row and row[-1] == "":
            row.pop()

        if not row or not row[0]:
            continue

        try:
            y_value = float(row[0])
        except ValueError:
            break

        values = [
            float(v) if v.lower() not in ("nan", "n/a") else np.nan
            for v in row[1:]
        ]

        # Skip malformed rows rather than silently misaligning data.
        if len(values) != len(x_mm):
            continue

        y_values.append(y_value)
        data.append(values)

    y_mm = np.array(y_values)
    Z = np.array(data, dtype=float)

    if Z.shape != (len(y_mm), len(x_mm)):
        raise ValueError(
            f"Wavefront array shape {Z.shape} does not match "
            f"coordinates ({len(y_mm)}, {len(x_mm)})."
        )

    return x_mm, y_mm, Z, zernike_rows, zernike_unit


# --------------------------------------------------
# Read data
# --------------------------------------------------
x_mm, y_mm, Z, zernike_rows, zernike_unit = read_csv_file(filename)

print(f"Wavefront array shape: {Z.shape}")
print(f"X coordinates: {len(x_mm)}")
print(f"Y coordinates: {len(y_mm)}")

# --------------------------------------------------
# Print Zernike coefficient table in the console
# --------------------------------------------------
print("\nZernike coefficients")
print(f"Coefficient unit: {zernike_unit}")
print("-" * 100)
print(f"{'Index':>5} {'n':>3} {'m':>4} {'Coefficient':>14}  Interpretation")
print("-" * 100)

for item in zernike_rows:
    print(
        f"{item['Index']:5d} "
        f"{item['Order n']:3d} "
        f"{item['Frequency m']:4d} "
        f"{item['Coefficient']:14.4f}  "
        f"{item['Interpretation']}"
    )

# Optional: make a concise summary of the main aberration families.
print("\nSelected primary aberration terms:")
for item in zernike_rows:
    if (item["Order n"], abs(item["Frequency m"])) in {
        (2, 0), (2, 2), (3, 1), (3, 3), (4, 0)
    }:
        print(
            f"  n={item['Order n']}, m={item['Frequency m']:+d}: "
            f"{item['Coefficient']:.4f} {zernike_unit} "
            f"— {item['Interpretation']}"
        )

# --------------------------------------------------
# Coordinate grids
# --------------------------------------------------
X, Y = np.meshgrid(x_mm, y_mm)

# --------------------------------------------------
# 2D wavefront map
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.pcolormesh(X, Y, Z, shading="auto", cmap="inferno")
ax.set_xlabel("x [mm]")
ax.set_ylabel("y [mm]")
# ax.set_title("Measured wavefront - 2D")
ax.set_title(filename.name)
ax.set_aspect("equal")
fig.colorbar(im, ax=ax, label=f"Wavefront [{zernike_unit}]")
plt.tight_layout()
fig.tight_layout()
frame_png = Path(str(filename).replace('.csv', '_2D.png'))
with frame_png.open("wb") as output_file:
    fig.savefig(output_file, format="png", dpi=150, bbox_inches="tight")


# --------------------------------------------------
# 3D wavefront surface
# --------------------------------------------------
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
surface = ax.plot_surface(
    X, Y, Z, cmap="inferno", edgecolor="none", antialiased=True
)
ax.set_xlabel("x [mm]")
ax.set_ylabel("y [mm]")
ax.set_zlabel(f"Wavefront [{zernike_unit}]")
# ax.set_title("Measured wavefront - 3D")
ax.set_title(filename.name)

ax.view_init(elev=30, azim=-135)
fig.colorbar(surface, ax=ax, shrink=0.6,
             label=f"Wavefront [{zernike_unit}]")
plt.tight_layout()
frame_png = Path(str(filename).replace('.csv', '_3D.png'))
with frame_png.open("wb") as output_file:
    fig.savefig(output_file, format="png", dpi=150, bbox_inches="tight")

# --------------------------------------------------
# Zernike coefficient table as a figure
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(13, max(4, 0.32 * len(zernike_rows) + 1.5)))
ax.axis("off")

table_data = [
    [
        item["Index"],
        item["Order n"],
        f'{item["Frequency m"]:+d}',
        f'{item["Coefficient"]:.4f}',
        item["Interpretation"]
    ]
    for item in zernike_rows
]

table = ax.table(
    cellText=table_data,
    colLabels=["Index", "Order n", "Frequency m",
               f"Coefficient [{zernike_unit}]", "Interpretation"],
    cellLoc="center",
    colLoc="center",
    loc="center"
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.35)

# ax.set_title("Zernike fit coefficients and optical interpretation", pad=18)
ax.set_title(filename.name)

plt.tight_layout()
plt.show()
frame_png = Path(str(filename).replace('.csv', '_table.png'))
with frame_png.open("wb") as output_file:
    fig.savefig(output_file, format="png", dpi=150, bbox_inches="tight")
