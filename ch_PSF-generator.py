#!/usr/bin/env python3
"""Generate PSFs over a defocus sweep with adjustable pupil aberrations.

System model
------------
- A 10 um pinhole at 600 mm object distance illuminates a thin-lens pupil.
- Nominal focal length is 100 mm at 540 nm (edit to match your calibration).
- PSFs are calculated at z = paraxial image distance + defocus.
- The Fresnel integral is evaluated with a single-FFT scaled Fresnel method.
  The source curvature, lens phase, and Fresnel input chirp are ADDED BEFORE
  exponentiation/sampling. This avoids aliasing from sampling the fast lens
  phase by itself.
- The output grid is oversampled and intensity is area-averaged into camera
  pixels (5.5 um by default).
- The 10 um pinhole is optionally approximated as an incoherent sum of laterally
  shifted point-source PSFs. This is a paraxial approximation for the small field
  subtended by the pinhole.
- Optional Gaussian LED spectral averaging includes a simple N-BK7 dispersion
  correction to focal length using the SCHOTT Sellmeier equation.

Aberration coefficients
-----------------------
Coefficients are RMS waves multiplying normalized Zernike modes over the
circular pupil, at the center wavelength:
    spherical: sqrt(5) * (6*rho^4 - 6*rho^2 + 1)
    astig 0/90 deg: sqrt(6) * rho^2 * cos(2*theta)
    astig 45 deg: sqrt(6) * rho^2 * sin(2*theta)
    coma x/y: sqrt(8) * (3*rho^3 - 2*rho) * cos(theta)/sin(theta)

This is an adjustable pupil-wavefront model, not an exact thick-lens ray trace.
The manufacturer lens prescription, actual surface errors, lens orientation,
mount clipping, and measured pupil illumination are not automatically inferred.
"""

from __future__ import annotations

import os
import csv
import math
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import shift as image_shift


# =============================================================================
# USER SETTINGS — EDIT THESE
# =============================================================================

# Source / nominal thin-lens geometry
WAVELENGTH_CENTER_NM = 540.0
FOCAL_LENGTH_AT_CENTER_MM = 100.0
OBJECT_DISTANCE_MM = 600.0
PINHOLE_DIAMETER_UM = 10.0

# Nominal clear aperture of the LA1509-A-ML is >90% of 25.4 mm.
# Use 22.86 mm as a conservative full clear aperture. If you put a diaphragm
# in front of the lens, set this to the diaphragm's clear diameter instead.
# PUPIL_DIAMETER_MM = 22.86
PUPIL_DIAMETER_MM = 10

# Defocus values relative to the thin-lens paraxial image plane.
# Negative = sensor closer to the lens; positive = sensor farther from the lens.
DEFOCUS_VALUES_MM = np.arange(-5.0, 5.0001, 1.0)

# Camera (IDS UI-3370CP Rev. 2)
CAMERA_PIXEL_UM = 5.5
CAMERA_CROP_PIXELS = 256      # crop centered around the PSF
OUTPUT_OVERSAMPLE = 3         # 3x3 high-resolution intensity samples per camera pixel

# Numerical grid. 1536 is a good quality/runtime compromise; increase to 2048
# if memory permits and you need better pupil sampling for large aberrations.
N_GRID = 1536

# Adjustable wavefront aberrations, coefficients in RMS waves at the pupil.
# Try one term at a time to see its signature.
SPHERICAL_RMS_WAVES = 0.8
ASTIG_0_90_RMS_WAVES = 0.0
ASTIG_45_RMS_WAVES = 0.0
COMA_X_RMS_WAVES = 0.0
COMA_Y_RMS_WAVES = 0.0

# Optional broadband LED model. Set to a measured LED FWHM if known.
# 0.0 means monochromatic at WAVELENGTH_CENTER_NM.
SPECTRUM_FWHM_NM = 0.0
N_SPECTRAL_SAMPLES = 7

# Include the finite 10 um pinhole as an incoherent sum of shifted PSF intensities.
INCLUDE_FINITE_PINHOLE = True
PINHOLE_RADIAL_RINGS = 3
PINHOLE_ANGULAR_SAMPLES = 8

# Output directory
OUTPUT_DIR = "psf_sweep_output"
SAVE_LOG_IMAGES = True
SHOW_PLOTS = True


# =============================================================================
# CONSTANTS AND LENS DISPERSION
# =============================================================================

PIXEL_M = CAMERA_PIXEL_UM * 1e-6
LAMBDA_CENTER_M = WAVELENGTH_CENTER_NM * 1e-9
OBJECT_DISTANCE_M = OBJECT_DISTANCE_MM * 1e-3
FOCAL_LENGTH_CENTER_M = FOCAL_LENGTH_AT_CENTER_MM * 1e-3
PUPIL_DIAMETER_M = PUPIL_DIAMETER_MM * 1e-3
PINHOLE_RADIUS_M = PINHOLE_DIAMETER_UM * 0.5e-6

# SCHOTT N-BK7 Sellmeier coefficients; wavelength in micrometres.
# n^2 - 1 = sum(B_i * lambda^2 / (lambda^2 - C_i)).
_N_BK7_B = (1.03961212, 0.231792344, 1.01046945)
_N_BK7_C = (0.00600069867, 0.0200179144, 103.560653)


def n_bk7(wavelength_m: float) -> float:
    """Refractive index of N-BK7 from the SCHOTT Sellmeier equation."""
    lam_um = wavelength_m * 1e6
    lam2 = lam_um * lam_um
    n2_minus_1 = 0.0
    for b, c in zip(_N_BK7_B, _N_BK7_C):
        n2_minus_1 += b * lam2 / (lam2 - c)
    return math.sqrt(1.0 + n2_minus_1)


def focal_length_at_wavelength(wavelength_m: float) -> float:
    """Approximate focal-length scaling from N-BK7 dispersion.

    The supplied focal length is treated as the EFL at the center wavelength.
    f(lambda) proportional to 1/(n(lambda)-1) is a thin-lens approximation.
    """
    n0 = n_bk7(LAMBDA_CENTER_M)
    n1 = n_bk7(wavelength_m)
    return FOCAL_LENGTH_CENTER_M * (n0 - 1.0) / (n1 - 1.0)


def paraxial_image_distance(focal_length_m: float) -> float:
    denom = 1.0 / focal_length_m - 1.0 / OBJECT_DISTANCE_M
    if denom <= 0:
        raise ValueError("This simple real-image model requires object distance > focal length.")
    return 1.0 / denom


Z_FOCUS_CENTER_M = paraxial_image_distance(FOCAL_LENGTH_CENTER_M)
DX_OUTPUT_M = PIXEL_M / OUTPUT_OVERSAMPLE


@dataclass(frozen=True)
class Aberrations:
    spherical_rms_waves: float = 0.0
    astig_0_90_rms_waves: float = 0.0
    astig_45_rms_waves: float = 0.0
    coma_x_rms_waves: float = 0.0
    coma_y_rms_waves: float = 0.0


ABERRATIONS = Aberrations(
    spherical_rms_waves=SPHERICAL_RMS_WAVES,
    astig_0_90_rms_waves=ASTIG_0_90_RMS_WAVES,
    astig_45_rms_waves=ASTIG_45_RMS_WAVES,
    coma_x_rms_waves=COMA_X_RMS_WAVES,
    coma_y_rms_waves=COMA_Y_RMS_WAVES,
)


def make_spectral_samples() -> tuple[np.ndarray, np.ndarray]:
    """Return wavelengths and normalized spectral weights."""
    center = WAVELENGTH_CENTER_NM
    fwhm = SPECTRUM_FWHM_NM
    if fwhm <= 0:
        return np.array([center * 1e-9]), np.array([1.0])

    n_samples = max(3, int(N_SPECTRAL_SAMPLES))
    # +/- 1.5 FWHM is roughly +/- 3.53 Gaussian sigma.
    wavelengths_nm = np.linspace(center - 1.5 * fwhm,
                                  center + 1.5 * fwhm,
                                  n_samples)
    weights = np.exp(-4.0 * np.log(2.0) * ((wavelengths_nm - center) / fwhm) ** 2)
    weights /= weights.sum()
    return wavelengths_nm * 1e-9, weights


def pinhole_offsets() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic approximately uniform-area samples over the pinhole disk."""
    if not INCLUDE_FINITE_PINHOLE or PINHOLE_DIAMETER_UM <= 0:
        return np.array([0.0]), np.array([0.0]), np.array([1.0])

    xs, ys, ws = [], [], []
    nr = max(1, int(PINHOLE_RADIAL_RINGS))
    nt = max(4, int(PINHOLE_ANGULAR_SAMPLES))
    for ir in range(nr):
        # Midpoint in equal-area radial coordinate.
        rho = math.sqrt((ir + 0.5) / nr)
        r = PINHOLE_RADIUS_M * rho
        for it in range(nt):
            theta = 2.0 * math.pi * it / nt
            xs.append(r * math.cos(theta))
            ys.append(r * math.sin(theta))
            ws.append(1.0 / (nr * nt))
    return np.asarray(xs), np.asarray(ys), np.asarray(ws)


def compute_highres_psf(
    defocus_mm: float,
    wavelength_m: float,
    aberrations: Aberrations,
    verbose: bool = False,
) -> tuple[np.ndarray, float]:
    """Compute a high-resolution PSF for a point source at one wavelength.

    Output is sampled on a fixed high-resolution grid with spacing
    CAMERA_PIXEL_UM / OUTPUT_OVERSAMPLE. The input pupil sample spacing is
    chosen for each z so the scaled Fresnel FFT lands exactly on that grid.
    """
    focal_m = focal_length_at_wavelength(wavelength_m)
    z_m = Z_FOCUS_CENTER_M + defocus_mm * 1e-3
    if z_m <= 0:
        raise ValueError("Camera propagation distance must be positive.")

    n = int(N_GRID)
    # Scaled-Fresnel sampling relation: dx_out = lambda*z/(N*dx_in).
    dx_in = wavelength_m * z_m / (n * DX_OUTPUT_M)
    coords = (np.arange(n, dtype=np.float64) - n / 2.0) * dx_in
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    r2 = xx * xx + yy * yy
    r = np.sqrt(r2)
    pupil_radius = PUPIL_DIAMETER_M / 2.0
    rho = r / pupil_radius
    theta = np.arctan2(yy, xx)
    pupil_mask = r <= pupil_radius

    # Source spherical wave, constant phase removed.
    r_source = np.sqrt(OBJECT_DISTANCE_M**2 + r2)
    k = 2.0 * np.pi / wavelength_m
    source_phase = k * (r_source - OBJECT_DISTANCE_M)

    # Thin-lens phase and Fresnel input chirp. IMPORTANT: add these phases
    # before exp(1j*phase); sampling the lens phase alone would alias severely.
    lens_phase = -k * r2 / (2.0 * focal_m)
    fresnel_input_chirp = k * r2 / (2.0 * z_m)

    # Normalized Zernike aberration functions (RMS over unit disk is 1).
    z_spherical = np.sqrt(5.0) * (6.0 * rho**4 - 6.0 * rho**2 + 1.0)
    z_astig0 = np.sqrt(6.0) * rho**2 * np.cos(2.0 * theta)
    z_astig45 = np.sqrt(6.0) * rho**2 * np.sin(2.0 * theta)
    z_coma_x = np.sqrt(8.0) * (3.0 * rho**3 - 2.0 * rho) * np.cos(theta)
    z_coma_y = np.sqrt(8.0) * (3.0 * rho**3 - 2.0 * rho) * np.sin(theta)

    opd_waves = (
        aberrations.spherical_rms_waves * z_spherical
        + aberrations.astig_0_90_rms_waves * z_astig0
        + aberrations.astig_45_rms_waves * z_astig45
        + aberrations.coma_x_rms_waves * z_coma_x
        + aberrations.coma_y_rms_waves * z_coma_y
    )
    aberration_phase = 2.0 * np.pi * opd_waves

    total_phase = (
        source_phase + lens_phase + fresnel_input_chirp + aberration_phase
    )

    # Pupil field amplitude is approximately 1/r for a point source.
    pupil_field = np.zeros((n, n), dtype=np.complex128)
    pupil_field[pupil_mask] = (
        np.exp(1j * total_phase[pupil_mask]) / r_source[pupil_mask]
    )

    if verbose:
        # Adjacent-phase-step diagnostic only inside the pupil.
        mask_x = pupil_mask[:, 1:] & pupil_mask[:, :-1]
        mask_y = pupil_mask[1:, :] & pupil_mask[:-1, :]
        dpx = np.diff(total_phase, axis=1)
        dpy = np.diff(total_phase, axis=0)
        step_x = np.max(np.abs(dpx[mask_x])) if np.any(mask_x) else 0.0
        step_y = np.max(np.abs(dpy[mask_y])) if np.any(mask_y) else 0.0
        print(f"    wavelength={wavelength_m*1e9:.2f} nm, z={z_m*1e3:.3f} mm, dx_pupil={dx_in*1e6:.2f} um, max phase step={max(step_x, step_y):.3f} rad")
        if max(step_x, step_y) > np.pi / 2:
            print("    WARNING: pupil phase step > pi/2; increase N_GRID for this aperture/aberration.")

    # Fresnel integral evaluated as FFT of the combined input integrand.
    spectrum = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(pupil_field))
    )
    u_out = spectrum * (dx_in * dx_in / (1j * wavelength_m * z_m))

    # Output quadratic phase (does not affect intensity, but included for completeness).
    x_out = (np.arange(n, dtype=np.float64) - n / 2.0) * DX_OUTPUT_M
    xo, yo = np.meshgrid(x_out, x_out, indexing="xy")
    output_chirp = np.exp(1j * k * (xo * xo + yo * yo) / (2.0 * z_m))
    u_out *= output_chirp
    intensity = np.abs(u_out) ** 2
    del xx, yy, r2, r, rho, theta, pupil_mask, pupil_field, spectrum, u_out, output_chirp

    return intensity, z_m


def convolve_finite_pinhole(
    point_intensity: np.ndarray,
    z_m: float,
    offset_x: np.ndarray,
    offset_y: np.ndarray,
    offset_w: np.ndarray,
) -> np.ndarray:
    """Incoherently average laterally shifted point-source PSFs.

    The point-source PSF is translated by the paraxial image shift
    x_img ~= -(z/object_distance)*x_source.
    """
    if len(offset_w) == 1:
        return point_intensity

    result = np.zeros_like(point_intensity, dtype=np.float64)
    for sx, sy, weight in zip(offset_x, offset_y, offset_w):
        x_shift_m = -(z_m / OBJECT_DISTANCE_M) * sx
        y_shift_m = -(z_m / OBJECT_DISTANCE_M) * sy
        shift_pixels_x = x_shift_m / DX_OUTPUT_M
        shift_pixels_y = y_shift_m / DX_OUTPUT_M
        shifted = image_shift(
            point_intensity,
            shift=(shift_pixels_y, shift_pixels_x),
            order=3,
            mode="constant",
            cval=0.0,
            prefilter=True,
        )
        result += weight * np.maximum(shifted, 0.0)
    return result


def highres_to_camera_pixels(highres: np.ndarray) -> np.ndarray:
    """Center-crop high-resolution image and integrate intensity per camera pixel."""
    factor = OUTPUT_OVERSAMPLE
    n_out = CAMERA_CROP_PIXELS
    width_hr = n_out * factor
    if width_hr > highres.shape[0] or width_hr > highres.shape[1]:
        raise ValueError("Camera crop is larger than the numerical output field.")
    start_y = highres.shape[0] // 2 - width_hr // 2
    start_x = highres.shape[1] // 2 - width_hr // 2
    crop = highres[start_y:start_y + width_hr, start_x:start_x + width_hr]
    integrated = crop.reshape(n_out, factor, n_out, factor).mean(axis=(1, 3))
    return integrated


def save_psf_image(image: np.ndarray, path: str, title: str, log_scale: bool = False) -> None:
    """Save a camera-sized view; individual images are normalized to their own peak."""
    norm = image / max(float(image.max()), np.finfo(float).tiny)
    extent_mm = CAMERA_CROP_PIXELS * CAMERA_PIXEL_UM * 1e-3 / 2.0
    plt.figure(figsize=(6.0, 5.2), dpi=150)
    if log_scale:
        shown = np.log10(np.maximum(norm, 1e-6))
        im = plt.imshow(
            shown,
            origin="lower",
            cmap="inferno",
            extent=(-extent_mm, extent_mm, -extent_mm, extent_mm),
            vmin=-6,
            vmax=0,
            interpolation="nearest",
        )
        cbar_label = "log10(normalized intensity)"
    else:
        im = plt.imshow(
            norm,
            origin="lower",
            cmap="inferno",
            extent=(-extent_mm, extent_mm, -extent_mm, extent_mm),
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        cbar_label = "Intensity normalized to peak"
    plt.xlabel("x at camera [mm]")
    plt.ylabel("y at camera [mm]")
    plt.title(title)
    plt.colorbar(im, label=cbar_label)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def generate_sweep(aberrations: Aberrations = ABERRATIONS) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    spectral_wavelengths, spectral_weights = make_spectral_samples()
    pin_x, pin_y, pin_w = pinhole_offsets()

    print("\nPSF sweep settings")
    print(f"  center wavelength: {WAVELENGTH_CENTER_NM:.2f} nm")
    print(f"  object distance:   {OBJECT_DISTANCE_MM:.3f} mm")
    print(f"  focal length at center wavelength: {FOCAL_LENGTH_AT_CENTER_MM:.3f} mm")
    print(f"  paraxial image distance: {Z_FOCUS_CENTER_M*1e3:.3f} mm")
    print(f"  pupil diameter:    {PUPIL_DIAMETER_MM:.3f} mm")
    print(f"  pixel size:        {CAMERA_PIXEL_UM:.3f} um")
    print(f"  output sampling:   {DX_OUTPUT_M*1e6:.3f} um ({OUTPUT_OVERSAMPLE}x oversampling)")
    print(f"  wavelengths used:  {len(spectral_wavelengths)}")
    print(f"  pinhole samples:   {len(pin_w)}")
    print(f"  aberrations (RMS waves): {aberrations}")

    raw_images = []
    normalized_images = []
    rows = []

    for i, dz_mm in enumerate(DEFOCUS_VALUES_MM):
        print(f"\n[{i+1}/{len(DEFOCUS_VALUES_MM)}] Defocus {dz_mm:+.2f} mm")
        spectral_accumulator = None
        z_center_m = Z_FOCUS_CENTER_M + dz_mm * 1e-3

        for j, (lam, sw) in enumerate(zip(spectral_wavelengths, spectral_weights)):
            highres_point, z_m = compute_highres_psf(
                float(dz_mm), float(lam), aberrations, verbose=(i == 0 and j == 0)
            )
            highres_extended = convolve_finite_pinhole(
                highres_point, z_m, pin_x, pin_y, pin_w
            )
            if spectral_accumulator is None:
                spectral_accumulator = sw * highres_extended
            else:
                spectral_accumulator += sw * highres_extended
            del highres_point, highres_extended

        camera_raw = highres_to_camera_pixels(spectral_accumulator)
        camera_raw = np.maximum(camera_raw, 0.0)
        peak = float(camera_raw.max())
        total = float(camera_raw.sum())
        camera_norm = camera_raw / max(peak, np.finfo(float).tiny)

        z_file = f"{dz_mm:+.1f}".replace("+", "p").replace("-", "m")
        base = f"psf_defocus_{z_file}mm"
        np.save(os.path.join(OUTPUT_DIR, base + "_raw.npy"), camera_raw)
        np.save(os.path.join(OUTPUT_DIR, base + "_norm.npy"), camera_norm)
        save_psf_image(
            camera_norm,
            os.path.join(OUTPUT_DIR, base + ".png"),
            f"PSF at defocus {dz_mm:+.1f} mm",
            log_scale=False,
        )
        if SAVE_LOG_IMAGES:
            save_psf_image(
                camera_norm,
                os.path.join(OUTPUT_DIR, base + "_log.png"),
                f"PSF at defocus {dz_mm:+.1f} mm — log scale",
                log_scale=True,
            )

        raw_images.append(camera_raw)
        normalized_images.append(camera_norm)
        rows.append({
            "defocus_mm": float(dz_mm),
            "sensor_distance_from_thin_lens_plane_mm": float(z_center_m * 1e3),
            "peak_raw_arbitrary_units": peak,
            "sum_in_camera_crop_arbitrary_units": total,
            "effective_pupil_diameter_mm": PUPIL_DIAMETER_MM,
            "spherical_rms_waves": aberrations.spherical_rms_waves,
            "astig_0_90_rms_waves": aberrations.astig_0_90_rms_waves,
            "astig_45_rms_waves": aberrations.astig_45_rms_waves,
            "coma_x_rms_waves": aberrations.coma_x_rms_waves,
            "coma_y_rms_waves": aberrations.coma_y_rms_waves,
            "spectrum_fwhm_nm": SPECTRUM_FWHM_NM,
        })

    raw_stack = np.stack(raw_images, axis=0)
    norm_stack = np.stack(normalized_images, axis=0)
    np.save(os.path.join(OUTPUT_DIR, "psf_sweep_raw_stack.npy"), raw_stack)
    np.save(os.path.join(OUTPUT_DIR, "psf_sweep_peak_normalized_stack.npy"), norm_stack)

    with open(os.path.join(OUTPUT_DIR, "psf_sweep_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Montage of individually peak-normalized PSFs, linear and log views.
    n = len(DEFOCUS_VALUES_MM)
    ncols = 4
    nrows = math.ceil(n / ncols)
    extent_mm = CAMERA_CROP_PIXELS * CAMERA_PIXEL_UM * 1e-3 / 2.0

    for log_scale, suffix in ((False, "montage_linear.png"), (True, "montage_log.png")):
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows), squeeze=False)
        for idx, ax in enumerate(axes.ravel()):
            if idx >= n:
                ax.axis("off")
                continue
            image = norm_stack[idx]
            if log_scale:
                display = np.log10(np.maximum(image, 1e-6))
                im = ax.imshow(display, origin="lower", cmap="inferno", extent=(-extent_mm, extent_mm, -extent_mm, extent_mm), vmin=-6, vmax=0)
            else:
                im = ax.imshow(image, origin="lower", cmap="inferno", extent=(-extent_mm, extent_mm, -extent_mm, extent_mm), vmin=0, vmax=1)
            ax.set_title(f"z = {DEFOCUS_VALUES_MM[idx]:+.1f} mm")
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]")
        fig.suptitle("Defocus sweep — each panel normalized to its own peak" + (" (log)" if log_scale else " (linear)"), y=1.002)
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, suffix), dpi=160, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

    # Compare central pixel and peak intensity versus defocus.
    center = CAMERA_CROP_PIXELS // 2
    centers = raw_stack[:, center, center]
    peaks = raw_stack.reshape(len(raw_stack), -1).max(axis=1)
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(DEFOCUS_VALUES_MM, centers / max(centers.max(), np.finfo(float).tiny), "o-", label="central camera pixel")
    plt.plot(DEFOCUS_VALUES_MM, peaks / max(peaks.max(), np.finfo(float).tiny), "s--", label="maximum camera pixel")
    plt.xlabel("Defocus from nominal focus [mm]")
    plt.ylabel("Relative intensity (normalized over sweep)")
    plt.title("Peak evolution with defocus")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "peak_vs_defocus.png"), dpi=160, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    print("\nDone. Results saved in:", os.path.abspath(OUTPUT_DIR))
    print("Useful outputs:")
    print("  montage_linear.png / montage_log.png")
    print("  psf_defocus_*mm.png and *_log.png")
    print("  psf_sweep_raw_stack.npy (raw camera-pixel intensities)")
    print("  psf_sweep_peak_normalized_stack.npy")
    print("  psf_sweep_summary.csv")
    print("  peak_vs_defocus.png")


if __name__ == "__main__":
    generate_sweep()
# PY
# python -m py_compile /mnt/data/psf_defocus_aberration_sweep.py
# ls -lh /mnt/data/psf_defocus_aberration_sweep.py