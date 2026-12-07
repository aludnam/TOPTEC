#!/usr/bin/env python3
"""Defocus-sweep PSFs using a ray-traced LA1509-A-ML lens wavefront.

The code ray-traces the nominal plano-convex lens surfaces (N-BK7, R=51.5 mm,
center thickness=3.6 mm) to derive a complex exit-pupil amplitude and optical
path. It then propagates that field to camera planes at several defocus values
using a scaled Fresnel FFT. A separate circular diaphragm immediately before
lens can be shifted laterally in x/y; the stop clips the ray-traced field at its
actual entrance-plane coordinates, while the lens clear aperture remains fixed.
Extra Zernike aberrations can be added on top of
the spherical aberration naturally present in the nominal surface ray trace.

This is a scalar diffraction/eikonal model, not a full vector Maxwell model.
It ignores polarization, Fresnel reflection/transmission variation, coating
phase, surface irregularity, mount clipping, and lens-manufacturing deviations.
The nominal surface geometry and orientation should be checked against the
actual mounted lens before quantitative metrology.

Requirements:
  pip install numpy scipy matplotlib pillow
"""

from __future__ import annotations

import os
import csv
import math
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.special import j1


# =============================================================================
# USER SETTINGS — EDIT THESE
# =============================================================================

WAVELENGTH_CENTER_NM = 540.0
OBJECT_DISTANCE_MM = 340.0       # source to first lens vertex
# OBJECT_DISTANCE_MM = 335.0       # source to first lens vertex
PINHOLE_DIAMETER_UM = 10.0

# LA1509-A-ML nominal geometry (Thorlabs catalogue values)
LENS_RADIUS_MM = 51.5
LENS_CENTER_THICKNESS_MM = 3.6

# True: curved surface faces source, flat surface faces camera.
# False: flat surface faces source, curved surface faces camera.
CURVED_SURFACE_TOWARD_SOURCE = True
# CURVED_SURFACE_TOWARD_SOURCE = False
print('CURVED_SURFACE_TOWARD_SOURCE:')
print(CURVED_SURFACE_TOWARD_SOURCE)


# Physical clear aperture of the lens, used as a clipping boundary.
# 22.86 mm is a conservative 90%-of-diameter approximation; actual CA may differ.
LENS_CLEAR_APERTURE_MM = 22.86

# Diameter of the diaphragm/stop immediately before the lens.
# Set this to the actual diaphragm opening. A 10 mm stop is used as an
# illustrative default so its lateral displacement can be seen without the
# lens edge immediately clipping it.
PUPIL_DIAMETER_MM = 22.
# PUPIL_DIAMETER_MM = 3.

# Diaphragm lateral-displacement sweep, in mm, measured in the plane just
# before the first lens surface. Each pair is (x_offset_mm, y_offset_mm).
# Start with offsets along x; add (0.0, 1.0), etc. for y/2D scans.
DIAPHRAGM_OFFSETS_MM = [
    (0.0, 0.0),
    # (0.5, 0.0),
    # (1.0, 0.0),
    # (2.0, 0.0),
]

# Defocus relative to the thick-lens paraxial focus at the center wavelength.
# Negative = sensor closer to the rear-vertex reference plane; positive = farther.
# DEFOCUS_VALUES_MM = np.arange(-5.0, 5.0001, 1.0)
DEFOCUS_VALUES_MM = np.array([-6.0,-5.0, -4.0, -3.0, -2, -1, 0, 1, 2, 3, 4,5  ])
# DEFOCUS_VALUES_MM = np.array([-6.0,-4.0, -3.0, -2, -1, 0])

# Optional override if you experimentally determine best focus. This value is
# the propagation distance from the model's rear-vertex reference plane to best
# focus, not a mount-face measurement. None uses the paraxial ray-matrix result.
REFERENCE_FOCUS_DISTANCE_MM = None

# IDS UI-3370CP Rev. 2 detector sampling
CAMERA_PIXEL_UM = 5.5
CAMERA_CROP_PIXELS = 256
OUTPUT_OVERSAMPLE = 3

# Numerics. Increase to 2048 for high aberration coefficients if RAM permits.
N_GRID = 1536
N_RAYTRACE_SAMPLES = 8193

# Additional aberrations (RMS waves at 540 nm) added to the ray-traced nominal
# lens wavefront. The actual nominal spherical aberration from the lens surfaces
# is already in the base wavefront; these are extra terms.
SPHERICAL_RMS_WAVES = 0.0
ASTIG_0_90_RMS_WAVES = -0.50
ASTIG_45_RMS_WAVES = 0.0
COMA_X_RMS_WAVES = -1.0
COMA_Y_RMS_WAVES = 0.0

# Optional Gaussian LED spectrum. 0 means monochromatic at 540 nm.
# Use the LED's measured/datasheet FWHM if known rather than guessing.
SPECTRUM_FWHM_NM = 0.0
N_SPECTRAL_SAMPLES = 7

# Treat the finite pinhole as an incoherent circular source whose paraxial
# image is convolved with each monochromatic PSF.
INCLUDE_FINITE_PINHOLE = True

appendix = ''
if CURVED_SURFACE_TOWARD_SOURCE:
    appendix = ''
else:
    appendix = '_lensFlipped'
    
    
OUTPUT_DIR = "new-distance{:}_psf_pupil{:0.1f}_sphericalRMS{:0.2f}".format(OBJECT_DISTANCE_MM,PUPIL_DIAMETER_MM, SPHERICAL_RMS_WAVES)+appendix
if COMA_X_RMS_WAVES != 0:
    OUTPUT_DIR += "_comaX{:0.2f}".format(COMA_X_RMS_WAVES)
if COMA_Y_RMS_WAVES != 0:
    OUTPUT_DIR += "_comaY{:0.2f}".format(COMA_Y_RMS_WAVES)
SAVE_LOG_IMAGES = True
SHOW_PLOTS = False


# =============================================================================
# CONSTANTS AND N-BK7 DISPERSION
# =============================================================================

WAVELENGTH_CENTER_M = WAVELENGTH_CENTER_NM * 1e-9
OBJECT_DISTANCE_M = OBJECT_DISTANCE_MM * 1e-3
PINHOLE_RADIUS_M = 0.5 * PINHOLE_DIAMETER_UM * 1e-6
LENS_RADIUS_M = LENS_RADIUS_MM * 1e-3
LENS_CENTER_THICKNESS_M = LENS_CENTER_THICKNESS_MM * 1e-3
CLEAR_APERTURE_RADIUS_M = 0.5 * LENS_CLEAR_APERTURE_MM * 1e-3
PIXEL_M = CAMERA_PIXEL_UM * 1e-6
DX_OUTPUT_M = PIXEL_M / OUTPUT_OVERSAMPLE

# SCHOTT N-BK7 Sellmeier coefficients; wavelength input in micrometres.
_N_BK7_B = (1.03961212, 0.231792344, 1.01046945)
_N_BK7_C = (0.00600069867, 0.0200179144, 103.560653)


def n_bk7(wavelength_m: float) -> float:
    lam_um = wavelength_m * 1e6
    lam2 = lam_um * lam_um
    n2 = 1.0
    for b, c in zip(_N_BK7_B, _N_BK7_C):
        n2 += b * lam2 / (lam2 - c)
    return math.sqrt(n2)


def paraxial_focus_distance(wavelength_m: float) -> float:
    """Paraxial image distance from the rear vertex for the chosen orientation."""
    n = n_bk7(wavelength_m)
    power_per_mm = (n - 1.0) / LENS_RADIUS_MM  # mm^-1
    s = OBJECT_DISTANCE_MM
    t_over_n = LENS_CENTER_THICKNESS_MM / n

    if CURVED_SURFACE_TOWARD_SOURCE:
        # Curved first surface; then translate through glass to rear planar vertex.
        a = 1.0 - power_per_mm * s
        z_mm = -(s + t_over_n * a) / a
    else:
        # Flat first surface; then curved rear surface at the thick-lens vertex.
        d = s + t_over_n
        z_mm = -d / (1.0 - power_per_mm * d)

    return z_mm * 1e-3


Z_FOCUS_CENTER_M = (
    paraxial_focus_distance(WAVELENGTH_CENTER_M)
    if REFERENCE_FOCUS_DISTANCE_MM is None
    else float(REFERENCE_FOCUS_DISTANCE_MM) * 1e-3
)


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


def spectral_samples() -> tuple[np.ndarray, np.ndarray]:
    if SPECTRUM_FWHM_NM <= 0:
        return np.array([WAVELENGTH_CENTER_M]), np.array([1.0])
    npts = max(3, int(N_SPECTRAL_SAMPLES))
    wavelengths_nm = np.linspace(
        WAVELENGTH_CENTER_NM - 1.5 * SPECTRUM_FWHM_NM,
        WAVELENGTH_CENTER_NM + 1.5 * SPECTRUM_FWHM_NM,
        npts,
    )
    weights = np.exp(
        -4.0 * np.log(2.0)
        * ((wavelengths_nm - WAVELENGTH_CENTER_NM) / SPECTRUM_FWHM_NM) ** 2
    )
    weights /= weights.sum()
    return wavelengths_nm * 1e-9, weights


def refract_into_medium(
    d_r: np.ndarray,
    d_z: np.ndarray,
    n_r: np.ndarray,
    n_z: np.ndarray,
    n_in: float,
    n_out: float,
) -> tuple[np.ndarray, np.ndarray]:
    """2-D vector Snell refraction. Surface normal points toward transmitted side."""
    cos_i = np.clip(d_r * n_r + d_z * n_z, -1.0, 1.0)
    eta = n_in / n_out
    sin2_t = eta * eta * np.maximum(0.0, 1.0 - cos_i * cos_i)
    if np.any(sin2_t > 1.0 + 1e-9):
        raise ValueError("Total internal reflection encountered in nominal ray trace.")
    cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin2_t))
    dtr = eta * (d_r - cos_i * n_r) + cos_t * n_r
    dtz = eta * (d_z - cos_i * n_z) + cos_t * n_z
    # Small numerical normalization correction.
    norm = np.sqrt(dtr * dtr + dtz * dtz)
    return dtr / norm, dtz / norm


def trace_exit_pupil(wavelength_m: float) -> dict[str, np.ndarray | float]:
    """Ray trace axisymmetric point-source bundle through both nominal surfaces.

    Returns radial exit-plane coordinate, relative optical path difference, and
    ray-bundle amplitude, all sampled from rays uniformly parameterized by
    radius at the entrance surface. A Jacobian correction approximates energy
    conservation as rays map to the exit reference plane.
    """
    n_glass = n_bk7(wavelength_m)
    r_in = np.linspace(0.0, CLEAR_APERTURE_RADIUS_M, int(N_RAYTRACE_SAMPLES))
    R = LENS_RADIUS_M
    t_center = LENS_CENTER_THICKNESS_M
    s = OBJECT_DISTANCE_M
    sphere_root = np.sqrt(np.maximum(R * R - r_in * r_in, 1e-30))

    if CURVED_SURFACE_TOWARD_SOURCE:
        # Front spherical surface: z = sag(r), rear reference plane: z = t_center.
        sag_front = R - sphere_root
        l_air = np.sqrt(r_in * r_in + (s + sag_front) ** 2)
        d_air_r = r_in / l_air
        d_air_z = (s + sag_front) / l_air

        # Normal pointing from air into glass on the front spherical surface.
        n_r = -r_in / R
        n_z = sphere_root / R
        d_glass_r, d_glass_z = refract_into_medium(
            d_air_r, d_air_z, n_r, n_z, 1.0, n_glass
        )

        l_glass = (t_center - sag_front) / d_glass_z
        r_exit = r_in + l_glass * d_glass_r
        r_rear_surface = r_exit.copy()  # rear surface is planar in this orientation
        opl = l_air + n_glass * l_glass
        theta_source = np.arctan2(r_in, s + sag_front)

    else:
        # Front plane at z=0, curved rear surface z=t_center-sag(r).
        l_air = np.sqrt(r_in * r_in + s * s)
        d_air_r = r_in / l_air
        d_air_z = s / l_air

        # Refraction at the plane surface (normal +z).
        d_glass_r, d_glass_z = refract_into_medium(
            d_air_r, d_air_z,
            np.zeros_like(r_in), np.ones_like(r_in),
            1.0, n_glass,
        )

        # Solve intersection with curved rear face by fixed-point iteration.
        l_glass = np.full_like(r_in, t_center) / np.maximum(d_glass_z, 1e-12)
        r_surface = r_in.copy()
        for _ in range(12):
            r_surface = r_in + l_glass * d_glass_r
            if np.any(r_surface >= R):
                raise ValueError("Ray reached outside the spherical surface; reduce aperture.")
            sag_rear = R - np.sqrt(np.maximum(R * R - r_surface * r_surface, 1e-30))
            l_glass = (t_center - sag_rear) / d_glass_z

        r_surface = r_in + l_glass * d_glass_r
        r_rear_surface = r_surface.copy()
        sphere_root_rear = np.sqrt(np.maximum(R * R - r_surface * r_surface, 1e-30))
        sag_rear = R - sphere_root_rear

        # Normal pointing from glass into air on the curved rear surface.
        n_r = r_surface / R
        n_z = sphere_root_rear / R
        d_out_r, d_out_z = refract_into_medium(
            d_glass_r, d_glass_z, n_r, n_z, n_glass, 1.0
        )

        # Continue rays to a common plane at the rear vertex z=t_center.
        l_air_after = sag_rear / d_out_z
        r_exit = r_surface + l_air_after * d_out_r
        opl = l_air + n_glass * l_glass + l_air_after
        theta_source = np.arctan2(r_in, s)

    if np.any(np.diff(r_exit) <= 0):
        raise ValueError(
            "Exit-pupil ray mapping is not monotonic for this aperture/orientation. "
            "Try a smaller pupil or inspect the ray trace."
        )

    # Subtract center-ray OPL; constant phase has no effect on intensity.
    opd = opl - opl[0]

    # Geometrical ray-bundle amplitude from power conservation:
    # dP ~ sin(theta) dtheta dphi; dA_exit ~ r_exit dr_exit dphi.
    dtheta_dr = np.gradient(theta_source, r_in, edge_order=2)
    dr_exit_dr = np.gradient(r_exit, r_in, edge_order=2)
    intensity_geom = np.zeros_like(r_in)
    intensity_geom[1:] = (
        np.sin(theta_source[1:])
        * dtheta_dr[1:]
        / np.maximum(r_exit[1:] * dr_exit_dr[1:], 1e-30)
    )
    intensity_geom[0] = intensity_geom[1]
    intensity_geom = np.maximum(intensity_geom, 0.0)
    amplitude = np.sqrt(intensity_geom)
    amplitude /= max(float(amplitude.max()), np.finfo(float).tiny)

    return {
        "r_in": r_in,
        "r_exit": r_exit,
        "r_rear_surface": r_rear_surface,
        "opd": opd,
        "amplitude": amplitude,
        "n_glass": n_glass,
        "paraxial_focus_m": paraxial_focus_distance(wavelength_m),
        "effective_focal_length_m": LENS_RADIUS_M / (n_glass - 1.0),
    }


def finite_pinhole_convolution(intensity: np.ndarray, z_m: float) -> np.ndarray:
    """Convolve intensity with the geometrical image of a uniform circular pinhole."""
    if not INCLUDE_FINITE_PINHOLE or PINHOLE_DIAMETER_UM <= 0:
        return intensity

    n_y, n_x = intensity.shape
    fx = np.fft.fftfreq(n_x, d=DX_OUTPUT_M)
    fy = np.fft.fftfreq(n_y, d=DX_OUTPUT_M)
    FX, FY = np.meshgrid(fx, fy, indexing="xy")
    image_radius = abs(z_m / OBJECT_DISTANCE_M) * PINHOLE_RADIUS_M
    q = 2.0 * np.pi * image_radius * np.sqrt(FX * FX + FY * FY)
    otf = np.ones_like(q)
    nonzero = q > 1e-12
    otf[nonzero] = 2.0 * j1(q[nonzero]) / q[nonzero]
    blurred = np.fft.ifft2(np.fft.fft2(intensity) * otf).real
    return np.maximum(blurred, 0.0)


def compute_highres_psf(
    defocus_mm: float,
    wavelength_m: float,
    ray_profile: dict[str, np.ndarray | float],
    aberrations: Aberrations,
    diaphragm_offset_x_mm: float = 0.0,
    diaphragm_offset_y_mm: float = 0.0,
    verbose: bool = False,
) -> tuple[np.ndarray, float]:
    """Propagate ray-traced exit-pupil field to one camera plane."""
    z_m = Z_FOCUS_CENTER_M + defocus_mm * 1e-3
    if z_m <= 0:
        raise ValueError("Camera propagation distance must be positive.")

    n = int(N_GRID)
    dx_in = wavelength_m * z_m / (n * DX_OUTPUT_M)
    coords = (np.arange(n, dtype=np.float64) - n / 2.0) * dx_in
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    r_grid = np.sqrt(xx * xx + yy * yy)

    r_in_profile = np.asarray(ray_profile["r_in"])
    r_exit = np.asarray(ray_profile["r_exit"])
    r_rear_profile = np.asarray(ray_profile["r_rear_surface"])
    opd_profile = np.asarray(ray_profile["opd"])
    amp_profile = np.asarray(ray_profile["amplitude"])
    pupil_edge = float(r_exit[-1])

    # Map each point on the rear reference plane back to the ray's entrance
    # coordinate immediately before the lens. This lets the diaphragm mask be
    # shifted in its actual physical plane rather than shifting the lens itself.
    r_in_grid = np.interp(
        r_grid.ravel(), r_exit, r_in_profile,
        left=float(r_in_profile[0]), right=float(r_in_profile[-1])
    ).reshape(n, n)
    r_rear_grid = np.interp(
        r_grid.ravel(), r_exit, r_rear_profile,
        left=float(r_rear_profile[0]), right=float(r_rear_profile[-1])
    ).reshape(n, n)

    opd_grid = np.interp(
        r_grid.ravel(), r_exit, opd_profile,
        left=float(opd_profile[0]), right=float(opd_profile[-1])
    ).reshape(n, n)
    amp_grid = np.interp(
        r_grid.ravel(), r_exit, amp_profile,
        left=float(amp_profile[0]), right=float(amp_profile[-1])
    ).reshape(n, n)

    # Lens clear aperture clips rays at the entrance and rear physical surfaces.
    clear_radius = 0.5 * LENS_CLEAR_APERTURE_MM * 1e-3
    lens_front_weight = np.clip(
        (clear_radius + 0.5 * dx_in - r_in_grid) / dx_in, 0.0, 1.0
    )
    lens_rear_weight = np.clip(
        (clear_radius + 0.5 * dx_in - r_rear_grid) / dx_in, 0.0, 1.0
    )
    pupil_edge_weight = np.clip(
        (pupil_edge + 0.5 * dx_in - r_grid) / dx_in, 0.0, 1.0
    )

    # Convert the rear-plane radial coordinate back into entrance-plane x/y
    # coordinates. For an axisymmetric ray mapping, the azimuth is preserved.
    xy_scale = np.divide(
        r_in_grid, r_grid,
        out=np.zeros_like(r_in_grid),
        where=(r_grid > 1e-15),
    )
    x_front = xx * xy_scale
    y_front = yy * xy_scale
    offset_x_m = float(diaphragm_offset_x_mm) * 1e-3
    offset_y_m = float(diaphragm_offset_y_mm) * 1e-3
    stop_radius = 0.5 * PUPIL_DIAMETER_MM * 1e-3
    r_from_stop_center = np.sqrt(
        (x_front - offset_x_m) ** 2 + (y_front - offset_y_m) ** 2
    )
    stop_weight = np.clip(
        (stop_radius + 0.5 * dx_in - r_from_stop_center) / dx_in,
        0.0, 1.0
    )

    amp_grid *= (
        pupil_edge_weight * lens_front_weight * lens_rear_weight * stop_weight
    )

    # Added Zernike terms are defined about the lens optical axis and normalized
    # to the full modeled clear pupil. The nominal lens aberration itself is
    # already contained in opd_grid; a decentered stop selects an off-axis part
    # of that wavefront.
    rho = r_grid / pupil_edge
    theta = np.arctan2(yy, xx)
    z_spherical = np.sqrt(5.0) * (6.0 * rho**4 - 6.0 * rho**2 + 1.0)
    z_astig0 = np.sqrt(6.0) * rho**2 * np.cos(2.0 * theta)
    z_astig45 = np.sqrt(6.0) * rho**2 * np.sin(2.0 * theta)
    z_coma_x = np.sqrt(8.0) * (3.0 * rho**3 - 2.0 * rho) * np.cos(theta)
    z_coma_y = np.sqrt(8.0) * (3.0 * rho**3 - 2.0 * rho) * np.sin(theta)

    extra_waves_center = (
        aberrations.spherical_rms_waves * z_spherical
        + aberrations.astig_0_90_rms_waves * z_astig0
        + aberrations.astig_45_rms_waves * z_astig45
        + aberrations.coma_x_rms_waves * z_coma_x
        + aberrations.coma_y_rms_waves * z_coma_y
    )
    extra_phase = 2.0 * np.pi * extra_waves_center * (WAVELENGTH_CENTER_M / wavelength_m)

    k = 2.0 * np.pi / wavelength_m
    fresnel_input_chirp = k * r_grid * r_grid / (2.0 * z_m)
    total_phase = k * opd_grid + fresnel_input_chirp + extra_phase
    pupil_integrand = amp_grid * np.exp(1j * total_phase)

    if verbose:
        in_pupil = pupil_edge_weight > 0.9
        mask_x = in_pupil[:, 1:] & in_pupil[:, :-1]
        mask_y = in_pupil[1:, :] & in_pupil[:-1, :]
        dpx = np.diff(total_phase, axis=1)
        dpy = np.diff(total_phase, axis=0)
        step_x = np.max(np.abs(dpx[mask_x])) if np.any(mask_x) else 0.0
        step_y = np.max(np.abs(dpy[mask_y])) if np.any(mask_y) else 0.0
        print(
            f"    lambda={wavelength_m*1e9:.2f} nm; z={z_m*1e3:.3f} mm; "
            f"dx_pupil={dx_in*1e6:.2f} um; max combined phase step={max(step_x, step_y):.3f} rad; "
            f"diaphragm offset=({diaphragm_offset_x_mm:+.3f}, {diaphragm_offset_y_mm:+.3f}) mm"
        )
        if max(step_x, step_y) > np.pi / 2:
            print("    WARNING: phase step > pi/2. Increase N_GRID, especially for large aberrations.")

    spectrum = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(pupil_integrand))
    )
    u_out = spectrum * (dx_in * dx_in / (1j * wavelength_m * z_m))

    # Output quadratic Fresnel phase. It does not change intensity but completes field propagation.
    x_out = (np.arange(n, dtype=np.float64) - n / 2.0) * DX_OUTPUT_M
    xo, yo = np.meshgrid(x_out, x_out, indexing="xy")
    u_out *= np.exp(1j * k * (xo * xo + yo * yo) / (2.0 * z_m))
    intensity = np.abs(u_out) ** 2

    del xx, yy, r_grid, opd_grid, amp_grid, rho, theta, extra_waves_center
    del extra_phase, fresnel_input_chirp, total_phase, pupil_integrand, spectrum, u_out, xo, yo
    return intensity, z_m


def highres_to_camera_pixels(highres: np.ndarray) -> np.ndarray:
    factor = OUTPUT_OVERSAMPLE
    n_out = CAMERA_CROP_PIXELS
    width_hr = n_out * factor
    if width_hr > highres.shape[0] or width_hr > highres.shape[1]:
        raise ValueError("Camera crop is larger than the numerical output field; increase N_GRID.")
    y0 = highres.shape[0] // 2 - width_hr // 2
    x0 = highres.shape[1] // 2 - width_hr // 2
    crop = highres[y0:y0 + width_hr, x0:x0 + width_hr]
    return crop.reshape(n_out, factor, n_out, factor).mean(axis=(1, 3))


def save_image(image: np.ndarray, path: str, title: str, log_scale: bool = False) -> None:
    norm = image / max(float(image.max()), np.finfo(float).tiny)
    half_fov_mm = CAMERA_CROP_PIXELS * CAMERA_PIXEL_UM * 1e-3 / 2.0
    plt.figure(figsize=(6.0, 5.2), dpi=150)
    if log_scale:
        shown = np.log10(np.maximum(norm, 1e-6))
        im = plt.imshow(
            shown, origin="lower", cmap="inferno",
            extent=(-half_fov_mm, half_fov_mm, -half_fov_mm, half_fov_mm),
            vmin=-6, vmax=0, interpolation="nearest"
        )
        label = "log10(normalized intensity)"
    else:
        im = plt.imshow(
            norm, origin="lower", cmap="inferno",
            extent=(-half_fov_mm, half_fov_mm, -half_fov_mm, half_fov_mm),
            vmin=0, vmax=1, interpolation="nearest"
        )
        label = "Intensity normalized to peak"
    plt.xlabel("x at camera [mm]")
    plt.ylabel("y at camera [mm]")
    plt.title(title)
    plt.colorbar(im, label=label)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def generate_sweep(
    aberrations: Aberrations = ABERRATIONS,
    diaphragm_offset_x_mm: float = 0.0,
    diaphragm_offset_y_mm: float = 0.0,
    output_dir: str = OUTPUT_DIR,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    wavelengths, weights = spectral_samples()
    profiles = [trace_exit_pupil(float(lam)) for lam in wavelengths]

    n_center = n_bk7(WAVELENGTH_CENTER_M)
    efl_center = LENS_RADIUS_M / (n_center - 1.0)
    print("\nActual-surface PSF sweep")
    print(f"  wavelength center: {WAVELENGTH_CENTER_NM:.3f} nm")
    print(f"  N-BK7 refractive index: {n_center:.6f}")
    print(f"  paraxial EFL from R/(n-1): {efl_center*1e3:.3f} mm")
    print(f"  orientation: {'curved surface toward source' if CURVED_SURFACE_TOWARD_SOURCE else 'flat surface toward source'}")
    print(f"  source distance: {OBJECT_DISTANCE_MM:.3f} mm from first vertex")
    print(f"  paraxial best focus: {Z_FOCUS_CENTER_M*1e3:.3f} mm from rear-vertex reference plane")
    print(f"  lens clear aperture: {LENS_CLEAR_APERTURE_MM:.3f} mm")
    print(f"  diaphragm diameter: {PUPIL_DIAMETER_MM:.3f} mm")
    print(f"  diaphragm offset: x={diaphragm_offset_x_mm:+.3f} mm, y={diaphragm_offset_y_mm:+.3f} mm")
    print(f"  pixel pitch: {CAMERA_PIXEL_UM:.3f} um; oversampled grid spacing {DX_OUTPUT_M*1e6:.3f} um")
    print(f"  wavelengths: {len(wavelengths)}; finite pinhole: {INCLUDE_FINITE_PINHOLE}")
    print(f"  additional aberrations (RMS waves at center wavelength): {aberrations}")
    for i, prof in enumerate(profiles):
        print(
            f"  lambda {wavelengths[i]*1e9:.2f} nm: "
            f"n={float(prof['n_glass']):.6f}, "
            f"EFL={float(prof['effective_focal_length_m'])*1e3:.3f} mm, "
            f"paraxial={float(prof['paraxial_focus_m'])*1e3:.3f} mm, "
            f"exit-pupil diameter={2*np.asarray(prof['r_exit'])[-1]*1e3:.3f} mm"
        )

    raw_images = []
    normalized_images = []
    csv_rows = []

    for i, dz_mm in enumerate(DEFOCUS_VALUES_MM):
        print(f"\n[{i+1}/{len(DEFOCUS_VALUES_MM)}] Defocus {dz_mm:+.2f} mm")
        highres_sum = None
        z_m = Z_FOCUS_CENTER_M + float(dz_mm) * 1e-3
        for j, (lam, sw, profile) in enumerate(zip(wavelengths, weights, profiles)):
            highres_point, z_lam = compute_highres_psf(
                float(dz_mm), float(lam), profile, aberrations,
                diaphragm_offset_x_mm=diaphragm_offset_x_mm,
                diaphragm_offset_y_mm=diaphragm_offset_y_mm,
                verbose=(i == 0 and j == 0)
            )
            highres_extended = finite_pinhole_convolution(highres_point, z_lam)
            highres_sum = sw * highres_extended if highres_sum is None else highres_sum + sw * highres_extended
            del highres_point, highres_extended

        camera_raw = np.maximum(highres_to_camera_pixels(highres_sum), 0.0)
        peak = float(camera_raw.max())
        total = float(camera_raw.sum())
        camera_norm = camera_raw / max(peak, np.finfo(float).tiny)

        # z_tag = f"{float(dz_mm):+0.1f}".replace("+", "p").replace("-", "m")
        z_tag = f"{float(dz_mm+10):+0.1f}".replace("+", "p").replace("-", "m")
        stem = f"psf_defocus_{z_tag}mm"
        np.save(os.path.join(output_dir, stem + "_raw.npy"), camera_raw)
        np.save(os.path.join(output_dir, stem + "_norm.npy"), camera_norm)

        # Save quantitative TIFFs as well as the display PNG:
        # 1) stem.tiff          = normalized float32 intensity in [0, 1]
        # 2) stem_uint16.tiff   = normalized 16-bit grayscale for easy viewing
        # The images are grayscale intensity arrays (no false-colour map).
        normalized_float32 = np.asarray(camera_norm, dtype=np.float32)
        Image.fromarray(normalized_float32).save(
            os.path.join(output_dir, stem + ".tiff")
        )
        normalized_uint16 = np.round(
            np.clip(camera_norm, 0.0, 1.0) * 65535.0
        ).astype(np.uint16)
        Image.fromarray(normalized_uint16).save(
            os.path.join(output_dir, stem + "_uint16.tiff")
        )

        # Also save unnormalized model intensity as float32. Its absolute scale
        # is arbitrary; use this file to preserve the computed values per frame.
        Image.fromarray(np.asarray(camera_raw, dtype=np.float32)).save(
            os.path.join(output_dir, stem + "_raw_float32.tiff")
        )

        save_image(camera_norm, os.path.join(output_dir, stem + ".png"), f"PSF at defocus {dz_mm:+.1f} mm")
        if SAVE_LOG_IMAGES:
            save_image(camera_norm, os.path.join(output_dir, stem + "_log.png"),
                       f"PSF at defocus {dz_mm:+.1f} mm — log scale", log_scale=True)

        raw_images.append(camera_raw)
        normalized_images.append(camera_norm)
        csv_rows.append({
            "defocus_mm": float(dz_mm),
            "camera_distance_from_rear_vertex_mm": z_m * 1e3,
            "peak_raw_arbitrary_units": peak,
            "sum_in_camera_crop_arbitrary_units": total,
            "lens_clear_aperture_mm": LENS_CLEAR_APERTURE_MM,
            "diaphragm_diameter_mm": PUPIL_DIAMETER_MM,
            "diaphragm_offset_x_mm": diaphragm_offset_x_mm,
            "diaphragm_offset_y_mm": diaphragm_offset_y_mm,
            "curved_surface_toward_source": CURVED_SURFACE_TOWARD_SOURCE,
            "extra_spherical_rms_waves": aberrations.spherical_rms_waves,
            "extra_astig_0_90_rms_waves": aberrations.astig_0_90_rms_waves,
            "extra_astig_45_rms_waves": aberrations.astig_45_rms_waves,
            "extra_coma_x_rms_waves": aberrations.coma_x_rms_waves,
            "extra_coma_y_rms_waves": aberrations.coma_y_rms_waves,
            "spectrum_fwhm_nm": SPECTRUM_FWHM_NM,
        })

    raw_stack = np.stack(raw_images, axis=0)
    norm_stack = np.stack(normalized_images, axis=0)
    np.save(os.path.join(output_dir, "psf_sweep_raw_stack.npy"), raw_stack)
    np.save(os.path.join(output_dir, "psf_sweep_peak_normalized_stack.npy"), norm_stack)

    with open(os.path.join(output_dir, "psf_sweep_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    half_fov_mm = CAMERA_CROP_PIXELS * CAMERA_PIXEL_UM * 1e-3 / 2.0
    ncols = 4
    nrows = math.ceil(len(DEFOCUS_VALUES_MM) / ncols)
    for log_scale, filename in ((False, "montage_linear.png"), (True, "montage_log.png")):
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows), squeeze=False)
        for idx, ax in enumerate(axes.ravel()):
            if idx >= len(DEFOCUS_VALUES_MM):
                ax.axis("off")
                continue
            image = norm_stack[idx]
            if log_scale:
                shown = np.log10(np.maximum(image, 1e-6))
                im = ax.imshow(shown, origin="lower", cmap="inferno",
                               extent=(-half_fov_mm, half_fov_mm, -half_fov_mm, half_fov_mm),
                               vmin=-6, vmax=0)
            else:
                im = ax.imshow(image, origin="lower", cmap="inferno",
                               extent=(-half_fov_mm, half_fov_mm, -half_fov_mm, half_fov_mm),
                               vmin=0, vmax=1)
            ax.set_title(f"z = {DEFOCUS_VALUES_MM[idx]:+.1f} mm")
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]")
        fig.suptitle("Defocus sweep — each image normalized to its own peak" + (" (log)" if log_scale else " (linear)"), y=1.002)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, filename), dpi=160, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

    center = CAMERA_CROP_PIXELS // 2
    central_peaks = raw_stack[:, center, center]
    max_peaks = raw_stack.reshape(len(raw_stack), -1).max(axis=1)
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(DEFOCUS_VALUES_MM, central_peaks / max(central_peaks.max(), 1e-300), "o-", label="central pixel")
    plt.plot(DEFOCUS_VALUES_MM, max_peaks / max(max_peaks.max(), 1e-300), "s--", label="maximum pixel")
    plt.xlabel("Defocus from nominal focus [mm]")
    plt.ylabel("Relative intensity (normalized over sweep)")
    plt.title("Peak evolution with defocus")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "peak_vs_defocus.png"), dpi=160, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close()

    print("\nDone. Results saved in:", os.path.abspath(OUTPUT_DIR))
    print("  Individual PNGs and log PNGs for each defocus")
    print("  Individual TIFFs: normalized float32, normalized uint16, and raw float32")
    print("  montage_linear.png / montage_log.png")
    print("  psf_sweep_raw_stack.npy / psf_sweep_peak_normalized_stack.npy")
    print("  psf_sweep_summary.csv / peak_vs_defocus.png")


if __name__ == "__main__":
    for offset_x_mm, offset_y_mm in DIAPHRAGM_OFFSETS_MM:
        def tag(value: float) -> str:
            return f"{value:+0.2f}".replace("+", "p").replace("-", "m").replace(".", "p")

        subdir = (
            f"diaphragm_dx_{tag(offset_x_mm)}mm_"
            f"dy_{tag(offset_y_mm)}mm"
        )
        run_dir = os.path.join(OUTPUT_DIR, subdir)
        generate_sweep(
            ABERRATIONS,
            diaphragm_offset_x_mm=float(offset_x_mm),
            diaphragm_offset_y_mm=float(offset_y_mm),
            output_dir=run_dir,
        )
