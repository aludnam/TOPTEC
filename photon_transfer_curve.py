# -*- coding: utf-8 -*-
"""
Created on Tue Nov  3 08:35:14 2026

@author: lab
"""


from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# USER SETTINGS
# ============================================================

DATA_DIR = Path(r"C:\Users\lab\Documents\Data\2026-10-21_PSF-L1509-flip\callibration-cam")

EXTENSIONS = ("*.tif", "*.tiff")

# Optional ROI: (y_start, y_end, x_start, x_end)
ROI = None
# Example: ROI = (100, 900, 100, 900)

LEVELS = range(10)
EXPECTED_IMAGES = 10

# Illumination levels used for linear fit
FIT_LEVELS = list(range(10))

# ============================================================
# IMAGE LOADING USING OPENCV
# ============================================================

def load_images(folder):

    files = []
    for ext in EXTENSIONS:
        files.extend(folder.glob(ext))

    files = sorted(files)

    if len(files) != EXPECTED_IMAGES:
        raise ValueError(
            f"{folder}: expected {EXPECTED_IMAGES} images, "
            f"found {len(files)}"
        )

    images = []

    for filename in files:

        # Preserve original bit depth and pixel values
        image = cv2.imread(
            str(filename),
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            raise IOError(f"Could not read image: {filename}")

        # Convert to grayscale if image is multi-channel
        if image.ndim == 3:
            if image.shape[2] == 3:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGR2GRAY
                )
            elif image.shape[2] == 4:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGRA2GRAY
                )
            else:
                raise ValueError(
                    f"Unexpected number of channels: {filename}"
                )

        image = image.astype(np.float64)

        if ROI is not None:
            y0, y1, x0, x1 = ROI
            image = image[y0:y1, x0:x1]

        images.append(image)

    shapes = [im.shape for im in images]

    if len(set(shapes)) != 1:
        raise ValueError(f"Image dimensions differ in {folder}")

    return np.stack(images)


# ============================================================
# PHOTON TRANSFER CURVE
# ============================================================

means = []
variances = []

for level in LEVELS:

    folder = DATA_DIR / f"int{level}"
    stack = load_images(folder)

    # Mean signal
    mean_signal = np.mean(stack)

    # Temporal variance across the 10 exposures,
    # calculated independently for every pixel
    temporal_variance = np.var(
        stack,
        axis=0,
        ddof=1
    )

    mean_variance = np.mean(temporal_variance)

    means.append(mean_signal)
    variances.append(mean_variance)

    print(
        f"int{level}: "
        f"mean = {mean_signal:.3f} ADU, "
        f"variance = {mean_variance:.3f} ADU^2"
    )

means = np.array(means)
variances = np.array(variances)


# ============================================================
# LINEAR FIT
# ============================================================

fit_indices = np.array(FIT_LEVELS)

slope, intercept = np.polyfit(
    means[fit_indices],
    variances[fit_indices],
    1
)

conversion_gain = 1.0 / slope  # electrons / ADU

read_noise_adu = np.sqrt(max(intercept, 0))
read_noise_electrons = read_noise_adu * conversion_gain

print("\n========== RESULTS ==========")
print(f"PTC slope:       {slope:.6f} ADU")
print(f"PTC intercept:   {intercept:.3f} ADU^2")
print(f"Conversion gain: {conversion_gain:.3f} electrons/ADU")
print(f"Read noise:      {read_noise_adu:.3f} ADU")
print(f"Read noise:      {read_noise_electrons:.2f} electrons")


# ============================================================
# PLOT
# ============================================================

x_fit = np.linspace(0, np.max(means) * 1.05, 300)
y_fit = slope * x_fit + intercept

plt.figure(figsize=(8, 6))

plt.plot(
    means, variances,
    "o", markersize=8,
    label="Measurements"
)

plt.plot(
    x_fit, y_fit,
    "-",
    label=f"Linear fit: slope = {slope:.5f}"
)

plt.plot(
    means[fit_indices],
    variances[fit_indices],
    "ro",
    markersize=10,
    fillstyle="none",
    label="Points used for fit"
)

plt.xlabel("Mean signal (ADU)")
plt.ylabel("Temporal variance (ADU$^2$)")
plt.title("Photon Transfer Curve")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    DATA_DIR / "photon_transfer_curve.png",
    dpi=200
)

plt.show()


# ============================================================
# SAVE RESULTS
# ============================================================

results = pd.DataFrame({
    "illumination_level": list(LEVELS),
    "mean_ADU": means,
    "variance_ADU2": variances
})

results.to_csv(
    DATA_DIR / "photon_transfer_results.csv",
    index=False
)

print("\nResults saved.")
