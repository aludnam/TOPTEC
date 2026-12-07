# -*- coding: utf-8 -*-
"""
Created on Wed Oct  7 23:55:25 2026

@author: lab
"""

# ============================================================
# FIT MEASURED PSF WITH DEFOCUS + SPHERICAL ABERRATION
#
# Uses a radial Fresnel/Hankel integral.
#
# This avoids the pupil aliasing problem of the previous
# 2-D FFT implementation.
#
# Fits:
#   Model A: effective pupil diameter + defocus
#   Model B: effective pupil diameter + defocus + W040
#
# W040 = primary spherical aberration in waves at pupil edge.
#
# ============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt

from scipy.special import j0
from scipy.integrate import simpson
from scipy.optimize import differential_evolution, minimize


# ============================================================
# 1. USER PARAMETERS
# ============================================================

IMAGE_FILE = r"C:\Users\lab\Documents\Data\2026-10-05_PSF\best_LA1509\z01mm_image2d.tiff"
# FILE = "z01mm_image2d.tiff"

# Optical system
wavelength = 540e-9             # m
f = 100e-3                      # m
object_distance = 600e-3       # m
pinhole_diameter = 10e-6       # m

# Nominal lens diameter
lens_diameter = 25.4e-3        # m

# Camera
pixel_size = 5.5e-6            # m


# ============================================================
# 2. FIT LIMITS
# ============================================================

# Effective illuminated pupil diameter
D_MIN_MM = 1.0
D_MAX_MM = 25.4

# Absolute defocus
DZ_MIN_MM = 0.01
DZ_MAX_MM = 10.0

# Spherical aberration
#
# W040 is phase error at the edge of the pupil in waves.
#
# Example:
#     W040 = 0.5
# means 0.5 wave OPD between pupil center and edge due
# to the rho^4 term.
#
W040_MIN = -5.0
W040_MAX = +5.0


# Radial region used for fitting
FIT_RADIUS_UM = 300.0


# Number of radial pupil samples.
# 4096 is normally sufficient because the phase is sampled
# in normalized pupil radius rather than by a 2-D FFT grid.
N_RHO = 4096


# Number of radial image samples used during optimization.
N_R_OUTPUT = 180


# ============================================================
# 3. LOAD TIFF
# ============================================================

img = cv2.imread(
    IMAGE_FILE,
    cv2.IMREAD_UNCHANGED
)

if img is None:
    raise FileNotFoundError(
        f"Cannot read: {IMAGE_FILE}"
    )

img = np.asarray(
    img,
    dtype=np.float64
)

if img.ndim != 2:
    raise ValueError(
        f"Expected 2-D grayscale image, got {img.shape}"
    )

Ny, Nx = img.shape

print("\n==========================================")
print("MEASURED IMAGE")
print("==========================================")

print("Size       :", img.shape)
print("Minimum    :", img.min())
print("Maximum    :", img.max())
print("Mean       :", img.mean())


# ============================================================
# 4. BACKGROUND ESTIMATION
# ============================================================

border = 20

background_pixels = np.concatenate([
    img[:border, :].ravel(),
    img[-border:, :].ravel(),
    img[:, :border].ravel(),
    img[:, -border:].ravel()
])

background = np.median(
    background_pixels
)

signal = img - background
signal = np.maximum(signal, 0)

print("Background :", background)


# ============================================================
# 5. FIND PSF CENTER
# ============================================================

Y, X = np.indices(img.shape)

peak_y, peak_x = np.unravel_index(
    np.argmax(signal),
    signal.shape
)

# Local centroid around peak
centroid_radius = 30

local_mask = (
    (X - peak_x)**2 +
    (Y - peak_y)**2
    <= centroid_radius**2
)

weights = signal * local_mask

center_x = (
    np.sum(X * weights) /
    np.sum(weights)
)

center_y = (
    np.sum(Y * weights) /
    np.sum(weights)
)

print(
    "Peak center:",
    peak_x,
    peak_y
)

print(
    "Centroid:",
    center_x,
    center_y
)


# ============================================================
# 6. COORDINATES OF MEASURED IMAGE
# ============================================================

Xc = (
    X - center_x
) * pixel_size

Yc = (
    Y - center_y
) * pixel_size

Rc = np.sqrt(
    Xc**2 + Yc**2
)

Rc_um = Rc * 1e6


# Normalize
measured = signal / signal.max()


# ============================================================
# 7. RADIAL AVERAGE
# ============================================================

def radial_average(
    image,
    radius_m,
    dr_m
):

    rbin = np.floor(
        radius_m / dr_m
    ).astype(int)

    nbins = rbin.max() + 1

    sum_i = np.bincount(
        rbin.ravel(),
        weights=image.ravel(),
        minlength=nbins
    )

    count = np.bincount(
        rbin.ravel(),
        minlength=nbins
    )

    count = np.maximum(count, 1)

    profile = sum_i / count

    radius = (
        np.arange(nbins) + 0.5
    ) * dr_m

    return radius, profile


dr_meas = pixel_size

r_meas, measured_profile = radial_average(
    measured,
    Rc,
    dr_meas
)

r_meas_um = r_meas * 1e6

measured_profile /= measured_profile.max()


# ============================================================
# 8. FITTING RANGE
# ============================================================

fit_mask = (
    r_meas_um <= FIT_RADIUS_UM
)

r_fit = r_meas[fit_mask]
target = measured_profile[fit_mask]


# ============================================================
# 9. GEOMETRICAL IMAGE DISTANCE
# ============================================================

image_distance = 1.0 / (
    1.0 / f -
    1.0 / object_distance
)

magnification = (
    -image_distance /
    object_distance
)

print("\n==========================================")
print("GEOMETRY")
print("==========================================")

print(
    f"Image distance = "
    f"{image_distance*1000:.3f} mm"
)

print(
    f"Magnification = "
    f"{magnification:.5f}"
)

print(
    f"10 um pinhole image = "
    f"{abs(magnification)*pinhole_diameter*1e6:.3f} um"
)


# ============================================================
# 10. RADIAL HANKEL PSF
# ============================================================

def calculate_psf_radial(
    D_mm,
    dz_mm,
    W040,
    r_out
):
    """
    Calculate radial intensity at camera.

    D_mm:
        effective illuminated pupil diameter

    dz_mm:
        positive magnitude of defocus

    W040:
        spherical aberration coefficient [waves]
        at pupil edge

    r_out:
        camera-plane radial coordinates [m]
    """

    D = D_mm * 1e-3
    dz = abs(dz_mm) * 1e-3

    # Actual camera distance from lens
    z = image_distance + dz

    k = 2.0 * np.pi / wavelength

    # --------------------------------------------------------
    # Normalized pupil coordinate
    # --------------------------------------------------------

    rho = np.linspace(
        0.0,
        1.0,
        N_RHO
    )

    # Physical pupil radius
    R = D / 2.0

    rp = R * rho

    # --------------------------------------------------------
    # Source spherical wave
    # --------------------------------------------------------

    source_distance = np.sqrt(
        object_distance**2 +
        rp**2
    )

    source_phase = (
        k *
        (
            source_distance -
            object_distance
        )
    )

    # --------------------------------------------------------
    # Thin lens phase
    # --------------------------------------------------------

    lens_phase = (
        -k *
        rp**2 /
        (2.0 * f)
    )

    # --------------------------------------------------------
    # Propagation quadratic phase
    # --------------------------------------------------------

    propagation_phase = (
        k *
        rp**2 /
        (2.0 * z)
    )

    # --------------------------------------------------------
    # Primary spherical aberration
    #
    # rho^4 term
    # --------------------------------------------------------

    spherical_phase = (
        2.0 *
        np.pi *
        W040 *
        rho**4
    )

    # --------------------------------------------------------
    # Total phase
    # --------------------------------------------------------

    phase = (
        source_phase +
        lens_phase +
        propagation_phase +
        spherical_phase
    )

    # --------------------------------------------------------
    # Field amplitude
    # --------------------------------------------------------

    amplitude = (
        1.0 /
        source_distance
    )

    pupil_field = (
        amplitude *
        np.exp(1j * phase)
    )

    # --------------------------------------------------------
    # Fresnel-Hankel integral
    #
    # U(r) ~ integral P(rho) J0(...) rho drho
    # --------------------------------------------------------

    r_out = np.asarray(
        r_out
    )

    # Argument of J0:
    #
    # k * r_out * rp / z
    #
    argument = (
        k *
        r_out[:, None] *
        rp[None, :] /
        z
    )

    B = j0(argument)

    integrand = (
        pupil_field *
        rho
    )

    field = (
        2.0 *
        np.pi *
        R**2 *
        simpson(
            integrand[None, :] * B,
            x=rho,
            axis=1
        )
    )

    intensity = (
        np.abs(field)**2
    )

    intensity /= intensity.max()

    return intensity


# ============================================================
# 11. MODEL RADIAL PROFILE
# ============================================================

def model_profile(
    params,
    use_spherical=True
):

    if use_spherical:

        D_mm, dz_mm, W040 = params

    else:

        D_mm, dz_mm = params

        W040 = 0.0

    return calculate_psf_radial(
        D_mm,
        dz_mm,
        W040,
        r_fit
    )


# ============================================================
# 12. FIT ERROR
# ============================================================

def objective(
    params,
    use_spherical=True
):
    """
    Fit in log intensity.

    This prevents the central maximum from completely
    dominating the result and makes the halo useful.
    """

    model = model_profile(
        params,
        use_spherical
    )

    floor = 1e-4

    target_log = np.log10(
        np.clip(
            target,
            floor,
            None
        )
    )

    model_log = np.log10(
        np.clip(
            model,
            floor,
            None
        )
    )

    r_um = r_fit * 1e6

    # Slightly emphasize the central region
    weights = (
        1.0 +
        2.0 *
        np.exp(
            -(r_um / 30.0)**2
        )
    )

    return np.average(
        (
            target_log -
            model_log
        )**2,
        weights=weights
    )


# ============================================================
# 13. MODEL A:
#    DEFOCUS + EFFECTIVE PUPIL
# ============================================================

print("\n==========================================")
print("MODEL A")
print("Defocus + effective pupil")
print("==========================================")

bounds_A = [
    (D_MIN_MM, D_MAX_MM),
    (DZ_MIN_MM, DZ_MAX_MM)
]

result_A_global = differential_evolution(
    lambda p:
        objective(
            p,
            use_spherical=False
        ),
    bounds_A,
    popsize=6,
    maxiter=12,
    seed=123,
    polish=False
)

result_A = minimize(
    lambda p:
        objective(
            p,
            use_spherical=False
        ),
    result_A_global.x,
    method="Powell",
    bounds=bounds_A
)

D_A = result_A.x[0]
dz_A = result_A.x[1]
error_A = result_A.fun

print(
    f"D_eff = {D_A:.4f} mm"
)

print(
    f"|dz|  = {dz_A:.4f} mm"
)

print(
    f"error = {error_A:.6g}"
)


# ============================================================
# 14. MODEL B:
#    DEFOCUS + PUPIL + SPHERICAL ABERRATION
# ============================================================

print("\n==========================================")
print("MODEL B")
print("Defocus + effective pupil + W040")
print("==========================================")

bounds_B = [
    (D_MIN_MM, D_MAX_MM),
    (DZ_MIN_MM, DZ_MAX_MM),
    (W040_MIN, W040_MAX)
]

result_B_global = differential_evolution(
    lambda p:
        objective(
            p,
            use_spherical=True
        ),
    bounds_B,
    popsize=7,
    maxiter=15,
    seed=456,
    polish=False
)

result_B = minimize(
    lambda p:
        objective(
            p,
            use_spherical=True
        ),
    result_B_global.x,
    method="Powell",
    bounds=bounds_B
)

D_B = result_B.x[0]
dz_B = result_B.x[1]
W040_B = result_B.x[2]
error_B = result_B.fun

print(
    f"D_eff = {D_B:.4f} mm"
)

print(
    f"|dz|  = {dz_B:.4f} mm"
)

print(
    f"W040  = {W040_B:.4f} waves"
)

print(
    f"error = {error_B:.6g}"
)


# ============================================================
# 15. COMPARE THE TWO MODELS
# ============================================================

improvement = (
    1.0 -
    error_B / error_A
) * 100.0

print("\n==========================================")
print("MODEL COMPARISON")
print("==========================================")

print(
    f"Model A error = {error_A:.6g}"
)

print(
    f"Model B error = {error_B:.6g}"
)

print(
    f"Improvement   = {improvement:.2f} %"
)

if improvement > 30:
    print(
        "\nStrong evidence that spherical aberration "
        "is important."
    )

elif improvement > 10:
    print(
        "\nModerate evidence for spherical aberration."
    )

else:
    print(
        "\nAdding W040 gives only a small improvement."
    )


# ============================================================
# 16. FINAL HIGH-RESOLUTION RADIAL MODELS
# ============================================================

r_plot_um = np.linspace(
    0,
    np.max(r_meas_um),
    600
)

r_plot = r_plot_um * 1e-6

model_A = calculate_psf_radial(
    D_A,
    dz_A,
    0.0,
    r_plot
)

model_B = calculate_psf_radial(
    D_B,
    dz_B,
    W040_B,
    r_plot
)

model_A /= model_A.max()
model_B /= model_B.max()


# ============================================================
# 17. RADIAL PROFILE COMPARISON
# ============================================================

plt.figure(
    figsize=(9, 5)
)

plt.semilogy(
    r_meas_um,
    measured_profile,
    "o",
    markersize=4,
    label="Measured"
)

plt.semilogy(
    r_plot_um,
    model_A,
    "--",
    linewidth=2,
    label=(
        f"Model A: "
        f"D={D_A:.2f} mm, "
        f"dz={dz_A:.2f} mm"
    )
)

plt.semilogy(
    r_plot_um,
    model_B,
    "-",
    linewidth=2,
    label=(
        f"Model B: "
        f"D={D_B:.2f} mm, "
        f"dz={dz_B:.2f} mm, "
        f"W040={W040_B:.2f} waves"
    )
)

plt.xlabel(
    "Radius [µm]"
)

plt.ylabel(
    "Normalized intensity"
)

plt.title(
    "Measured PSF vs defocus-only and spherical-aberration models"
)

plt.grid(
    True,
    which="both",
    alpha=0.3
)

plt.legend()

plt.tight_layout()

plt.show()


# ============================================================
# 18. LINEAR SCALE PROFILE
# ============================================================

plt.figure(
    figsize=(9, 5)
)

plt.plot(
    r_meas_um,
    measured_profile,
    "o",
    markersize=4,
    label="Measured"
)

plt.plot(
    r_plot_um,
    model_A,
    "--",
    linewidth=2,
    label="Defocus only"
)

plt.plot(
    r_plot_um,
    model_B,
    "-",
    linewidth=2,
    label="Defocus + spherical"
)

plt.xlim(
    0,
    FIT_RADIUS_UM
)

plt.xlabel(
    "Radius [µm]"
)

plt.ylabel(
    "Normalized intensity"
)

plt.title(
    "PSF core"
)

plt.grid(
    True,
    alpha=0.3
)

plt.legend()

plt.tight_layout()

plt.show()


# ============================================================
# 19. CONSTRUCT 2-D FITTED PSF
# ============================================================

# Interpolate radial model back onto measured 2-D grid.

model_image_A = np.interp(
    Rc_um.ravel(),
    r_plot_um,
    model_A
).reshape(
    img.shape
)

model_image_B = np.interp(
    Rc_um.ravel(),
    r_plot_um,
    model_B
).reshape(
    img.shape
)


# ============================================================
# 20. DISPLAY MEASUREMENT
# ============================================================

plt.figure(
    figsize=(6, 6)
)

plt.imshow(
    measured,
    origin="lower",
    cmap="inferno",
    vmin=0,
    vmax=1
)

plt.xlabel("x [pixel]")
plt.ylabel("y [pixel]")

plt.title(
    "Measured PSF"
)

plt.colorbar(
    label="Normalized intensity"
)

plt.tight_layout()

plt.show()


# ============================================================
# 21. DISPLAY MODEL A
# ============================================================

plt.figure(
    figsize=(6, 6)
)

plt.imshow(
    model_image_A,
    origin="lower",
    cmap="inferno",
    vmin=0,
    vmax=1
)

plt.xlabel("x [pixel]")
plt.ylabel("y [pixel]")

plt.title(
    "Model A: defocus only"
)

plt.colorbar(
    label="Normalized intensity"
)

plt.tight_layout()

plt.show()


# ============================================================
# 22. DISPLAY MODEL B
# ============================================================

plt.figure(
    figsize=(6, 6)
)

plt.imshow(
    model_image_B,
    origin="lower",
    cmap="inferno",
    vmin=0,
    vmax=1
)

plt.xlabel("x [pixel]")
plt.ylabel("y [pixel]")

plt.title(
    "Model B: defocus + spherical aberration"
)

plt.colorbar(
    label="Normalized intensity"
)

plt.tight_layout()

plt.show()


# ============================================================
# 23. LOG RESIDUALS
# ============================================================

eps = 1e-4

log_measured = np.log10(
    measured + eps
)

log_A = np.log10(
    model_image_A + eps
)

log_B = np.log10(
    model_image_B + eps
)

residual_A = (
    log_A -
    log_measured
)

residual_B = (
    log_B -
    log_measured
)


plt.figure(
    figsize=(14, 5)
)

plt.subplot(1, 2, 1)

plt.imshow(
    residual_A,
    origin="lower",
    cmap="coolwarm"
)

plt.title(
    "Residual: defocus-only model"
)

plt.colorbar(
    label="log10(model / measurement)"
)

plt.subplot(1, 2, 2)

plt.imshow(
    residual_B,
    origin="lower",
    cmap="coolwarm"
)

plt.title(
    "Residual: + spherical aberration"
)

plt.colorbar(
    label="log10(model / measurement)"
)

plt.tight_layout()

plt.show()


# ============================================================
# 24. PHYSICAL INTERPRETATION
# ============================================================

print("\n==========================================")
print("PHYSICAL INTERPRETATION")
print("==========================================")

print(
    f"Gaussian image plane : "
    f"{image_distance*1e3:.3f} mm"
)

print(
    f"Best Model A camera distance : "
    f"{(image_distance + dz_A*1e-3)*1e3:.3f} mm"
)

print(
    f"Best Model B camera distance : "
    f"{(image_distance + dz_B*1e-3)*1e3:.3f} mm"
)

print()

print(
    f"Model B effective pupil = "
    f"{D_B:.3f} mm"
)

print(
    f"Model B spherical aberration W040 = "
    f"{W040_B:.3f} waves"
)

# Geometrical blur diameter associated with effective pupil
blur_diameter_um = (
    D_B *
    dz_B /
    120.0 *
    1000.0
)

print(
    f"Approx. geometric defocus diameter = "
    f"{blur_diameter_um:.1f} um"
)

print(
    f"Equivalent camera pixels = "
    f"{blur_diameter_um / (pixel_size*1e6):.1f}"
)


# ============================================================
# 25. SAVE RESULTS
# ============================================================

np.save(
    "measured_psf.npy",
    measured
)

np.save(
    "model_defocus_only.npy",
    model_image_A
)

np.save(
    "model_spherical.npy",
    model_image_B
)

with open(
    "psf_fit_results.txt",
    "w"
) as f_out:

    f_out.write(
        "PSF fit results\n"
    )

    f_out.write(
        "========================\n"
    )

    f_out.write(
        f"Model A D_eff [mm] = {D_A}\n"
    )

    f_out.write(
        f"Model A dz [mm] = {dz_A}\n"
    )

    f_out.write(
        f"Model A error = {error_A}\n\n"
    )

    f_out.write(
        f"Model B D_eff [mm] = {D_B}\n"
    )

    f_out.write(
        f"Model B dz [mm] = {dz_B}\n"
    )

    f_out.write(
        f"Model B W040 [waves] = {W040_B}\n"
    )

    f_out.write(
        f"Model B error = {error_B}\n"
    )

    f_out.write(
        f"Improvement [%] = {improvement}\n"
    )

print("\nResults saved.")