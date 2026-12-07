#!/usr/bin/env python3
"""Fit Zernike aberrations to a measured multi-defocus PSF TIFF stack (reversed defocus-phase convention).

The propagation model is copied from the user's supplied Zernike PSF generator:
- RMS-normalized Zernike phase modes in waves
- the same scaled, single-FFT Fresnel intensity propagation
- the same 5.5 um camera pixel integration by subpixel interpolation

Fits a common camera distance for the middle frame, optional effective pupil
size, a selected set of Zernike coefficients, one common intensity scale, and
uses robust loss for noisy measurements. Each frame is allowed its own measured
subpixel image center; the predicted PSF is shifted to that center before the
fit, so center drift does not bias the fitted shape coefficients.

IMPORTANT MODEL CONVENTION
-------------------------
The Zernike definitions and scaled Fresnel propagation follow the user's pasted generator.
IMPORTANT: this diagnostic variant reverses ONLY the quadratic residual-defocus phase
relative to the supplied generator, to test the observed opposite evolution. The
physical camera distance itself still increases with frame index. If this variant
fits better, investigate the reference wavefront/focus convention before treating
the sign flip as a physically validated lens model.
The pupil diameter is FIXED (not fitted). The fitted distance is the camera
position for page 0; later pages are assumed to be acquired at successively
larger lens-to-camera distances, with 1 mm increments: 0, 1, ..., 10 mm.
The generator's reference focus (IMAGE_DISTANCE_MM) remains fixed, while the
camera distance of the first frame is optimized. This lets the fit place the
whole measured sweep on the correct side of the model's best-focus plane.

Expected stack: (11, 128, 128), in the order avg_z000, avg_z001, ..., avg_z010.
If the TIFF pages are in reverse order, reverse FRAME_OFFSETS_MM or reorder the
stack before fitting. The fitted distance uses the generator's pupil/reference-
plane coordinate; in this thin-lens/Zernike model it may not equal a mechanical
measurement from the rear vertex of the thick LA1509 lens.

Dependencies: pip install numpy scipy matplotlib tifffile
"""

from __future__ import annotations
from pathlib import Path
import csv
import json
import time
import numpy as np
import tifffile
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, map_coordinates, shift as ndi_shift
from scipy.signal import fftconvolve
from scipy.optimize import least_squares

# ============================= USER SETTINGS =============================

DATA_ROOT = Path(r"C:\Users\lab\Documents\Data\2026-10-21_PSF-L1509-flip")
# IMAGE_NAME = "L1509_CurvedToPinhole_multi_z_cropped_bgsub_128x128.tiff"
# IMAGE_NAME = "L1509_CurvedToPinhole-LensTilt5deg_multi_z_cropped_128x128.tiff"
IMAGE_NAME = "L1509_CurvedToPinhole-LensTilt2deg_multi_z_cropped_128x128.tiff"
# IMAGE_NAME = "L1509_CurvedToCamera_multi_z_cropped_128x128.tiff"
# If the stack is elsewhere, replace with a full path, e.g.:
# IMAGE_FILE = Path(r"C:\...\L1509_CurvedToPinhole_multi_z_cropped_bgsub_128x128.tiff")
IMAGE_FILE: Path | None = None

OUTPUT_DIR = Path("zernike_psf_fit_results_reversed_defocus_phase_refined_centering_gaussian_blur")

# Values copied from the supplied PSF generator.
WAVELENGTH_NM = 540.0
FOCAL_LENGTH_MM = 100.0       # recorded for reference; propagation uses reference focus below
OBJECT_DISTANCE_MM = 340.0    # copied from supplied generator
REFERENCE_FOCUS_MM = 140.0    # copied from supplied generator's IMAGE_DISTANCE_MM
CAMERA_PIXEL_UM = 5.5
OUTPUT_PIXELS = 128
PUPIL_WINDOW_MM = 32.0
N_PUPIL_FIT = 384             # fast fit grid; try 768 or 1024 to validate final result
PIXEL_INTEGRATION_SAMPLES = 3

# Pages are assumed ordered z000, z001, ..., z010. Each step moves the camera
# 1 mm farther from the lens. This avoids silently treating page 0 as -5 mm.
FRAME_OFFSETS_MM = np.arange(0.0, 11.0, 1.0)

# Fit the lens-camera distance for page 0. If page 5 is expected to be near
# focus at about 140 mm, a sensible initial value is 135 mm.
DELTA = 3.2
CAMERA_DISTANCE_FIRST_FRAME_START_MM = REFERENCE_FOCUS_MM-DELTA
CAMERA_DISTANCE_FIRST_FRAME_BOUNDS_MM = (REFERENCE_FOCUS_MM-DELTA, REFERENCE_FOCUS_MM-DELTA+.01)

# Do NOT fit pupil diameter: keep the value from the supplied generator.
# Change this only if you know the physical diaphragm/effective pupil diameter.
FIT_PUPIL_DIAMETER = False
PUPIL_DIAMETER_START_MM = 22.86  # unused when FIT_PUPIL_DIAMETER=False
PUPIL_DIAMETER_BOUNDS_MM = (3.0, 22.86)  # unused when FIT_PUPIL_DIAMETER=False
PUPIL_DIAMETER_FIXED_MM = 22.86
DIAPHRAGM_OFFSET_XY_MM = (0.0, 0.0)

# Start conservatively with low-order modes. Add other supported names if needed.
# Values are coefficients in RMS waves at WAVELENGTH_NM.
FIT_COEFFICIENTS = [
    "spherical_Z40",
    # "astigmatism_0_90",
    # "astigmatism_45",
    # "coma_x",
    # "coma_y",
    # "trefoil_x",
    # "trefoil_y"
]
COEFFICIENT_START_WAVES = {
    "spherical_Z40": 2,
    "astigmatism_0_90": 0.,
    "astigmatism_45": 0.,
    "coma_x": -0.,
    "coma_y": -0.,
    "trefoil_x": 0.,
    "trefoil_y": 0.,
    # "spherical_Z40": 0.84,
    # "astigmatism_0_90": 0.41,
    # "astigmatism_45": 0.64,
    # "coma_x": -0.366,
    # "coma_y": -0.270,
    # "trefoil_x": 0.,
    # "trefoil_y": 0.,
}
COEFFICIENT_BOUNDS_WAVES = {
    "spherical_Z40": (-3.0, 3.0),
    "astigmatism_0_90": (-2.0, 2.0),
    "astigmatism_45": (-2.0, 2.0),
    "coma_x": (-2.0, 2.0),
    "coma_y": (-2.0, 2.0),
    "trefoil_x": (-1.5, 1.5),
    "trefoil_y": (-1.5, 1.5),
    "secondary_astig_0_90": (-1.5, 1.5),
    "secondary_astig_45": (-1.5, 1.5),
    "quadrafoil_x": (-1.5, 1.5),
    "quadrafoil_y": (-1.5, 1.5),
    "secondary_spherical_Z60": (-1.5, 1.5),
    "defocus_Z20": (-1.0, 1.0),
    "tilt_x": (-1.0, 1.0),
    "tilt_y": (-1.0, 1.0),
}

# Robust least-squares settings. Reduce MAX_NFEV if you want a quicker first fit.
LOSS = "soft_l1"
F_SCALE = 0.025                 # residual scale in units of common normalized signal
MAX_NFEV = 5
VERBOSE = 2

# Set to False only if you have externally fixed/registered every PSF center.
ESTIMATE_AND_ACCOUNT_FOR_FRAME_CENTERS = True
CENTER_SMOOTH_SIGMA = 2.0
CENTER_SEARCH_FRACTION = 0.45   # search near the crop center, robust to distant noise pixels
CENTER_CENTROID_RADIUS_PX = 12.0

# Fit one global Gaussian blur width applied to each simulated intensity PSF.
# Sigma is in camera pixels; this is a phenomenological smoothing term, not
# by itself a proof that source incoherence is the cause.
FIT_GAUSSIAN_BLUR = True
GAUSSIAN_BLUR_SIGMA_START_PX = 0.5
GAUSSIAN_BLUR_SIGMA_BOUNDS_PX = (0.0, 1.5)

# Refine the initial center estimates jointly with the optical fit. Each frame
# gets a subpixel (x,y) correction bounded to a small neighborhood.
FIT_FRAME_CENTER_CORRECTIONS = True
CENTER_CORRECTION_BOUND_PX = 6.0
CENTER_CORRECTION_SCALE_PX = 0.35
CENTER_CORRECTION_PRIOR_WEIGHT = 0.0005  # very weak regularization; let data correct frame-specific drift

# After the optical fit, independently fine-register every simulated frame to its
# measured counterpart. This catches residual offsets (e.g. a systematic shift at +6 mm).
POSTFIT_FRAME_ALIGNMENT = True
POSTFIT_ALIGNMENT_BOUND_PX = 5.0

# ======================== ZERNIKE PHASE (from generator) ========================

def zernike_phase_waves(rho: np.ndarray, theta: np.ndarray,
                        coeffs: dict[str, float]) -> np.ndarray:
    """Build a phase map as a sum of RMS-normalized Zernike modes in waves."""
    r2 = rho * rho
    r3 = r2 * rho
    r4 = r2 * r2
    r6 = r4 * r2
    c1 = np.cos(theta)
    s1 = np.sin(theta)
    c2 = np.cos(2.0 * theta)
    s2 = np.sin(2.0 * theta)
    c3 = np.cos(3.0 * theta)
    s3 = np.sin(3.0 * theta)
    c4 = np.cos(4.0 * theta)
    s4 = np.sin(4.0 * theta)
    modes = {
        "tilt_x": 2.0 * rho * c1,
        "tilt_y": 2.0 * rho * s1,
        "defocus_Z20": np.sqrt(3.0) * (2.0 * r2 - 1.0),
        "astigmatism_0_90": np.sqrt(6.0) * r2 * c2,
        "astigmatism_45": np.sqrt(6.0) * r2 * s2,
        "coma_x": np.sqrt(8.0) * (3.0 * r3 - 2.0 * rho) * c1,
        "coma_y": np.sqrt(8.0) * (3.0 * r3 - 2.0 * rho) * s1,
        "trefoil_x": np.sqrt(8.0) * r3 * c3,
        "trefoil_y": np.sqrt(8.0) * r3 * s3,
        "spherical_Z40": np.sqrt(5.0) * (6.0 * r4 - 6.0 * r2 + 1.0),
        "secondary_astig_0_90": np.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * c2,
        "secondary_astig_45": np.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * s2,
        "quadrafoil_x": np.sqrt(10.0) * r4 * c4,
        "quadrafoil_y": np.sqrt(10.0) * r4 * s4,
        "secondary_spherical_Z60": np.sqrt(7.0) * (20.0 * r6 - 30.0 * r4 + 12.0 * r2 - 1.0),
    }
    phase_waves = np.zeros_like(rho, dtype=np.float64)
    for name, coeff in coeffs.items():
        if name not in modes:
            raise ValueError(f"Unknown Zernike coefficient {name!r}; valid: {list(modes)}")
        phase_waves += float(coeff) * modes[name]
    return phase_waves


# ======================== LOAD/REGISTER STACK ========================

def locate_input() -> Path:
    if IMAGE_FILE is not None:
        p = Path(IMAGE_FILE)
        if p.is_file():
            return p
        raise FileNotFoundError(f"IMAGE_FILE does not exist: {p}")
    cwd_candidate = Path(IMAGE_NAME)
    if cwd_candidate.is_file():
        return cwd_candidate
    if DATA_ROOT.is_dir():
        matches = list(DATA_ROOT.rglob(IMAGE_NAME))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print("Found multiple matching stacks; using the first:")
            for p in matches:
                print("  ", p)
            return matches[0]
    raise FileNotFoundError(
        f"Could not find {IMAGE_NAME!r}. Set IMAGE_FILE at the top of this script."
    )


def load_stack(path: Path) -> np.ndarray:
    stack = np.asarray(tifffile.imread(path), dtype=np.float64)
    stack = np.squeeze(stack)
    if stack.ndim != 3:
        raise ValueError(f"Expected a 3-D multi-page TIFF stack; got {stack.shape}")
    if stack.shape[0] == len(FRAME_OFFSETS_MM) and stack.shape[1:] == (OUTPUT_PIXELS, OUTPUT_PIXELS):
        pass
    elif stack.shape[-1] == len(FRAME_OFFSETS_MM) and stack.shape[:2] == (OUTPUT_PIXELS, OUTPUT_PIXELS):
        stack = np.moveaxis(stack, -1, 0)
    else:
        raise ValueError(
            f"Expected shape ({len(FRAME_OFFSETS_MM)}, {OUTPUT_PIXELS}, {OUTPUT_PIXELS}) "
            f"or ({OUTPUT_PIXELS}, {OUTPUT_PIXELS}, {len(FRAME_OFFSETS_MM)}); got {stack.shape}. "
            "Check FRAME_OFFSETS_MM and OUTPUT_PIXELS."
        )
    if not np.isfinite(stack).all():
        print("Warning: NaN/Inf pixels found; replacing them with 0 for fitting.")
        stack = np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0)
    return stack


def border_median(image: np.ndarray, width: int = 8) -> float:
    pix = np.concatenate([
        image[:width, :].ravel(), image[-width:, :].ravel(),
        image[:, :width].ravel(), image[:, -width:].ravel()
    ])
    return float(np.median(pix))


def estimate_center(image: np.ndarray) -> tuple[float, float]:
    """Estimate a robust approximate (x,y) center from a smoothed frame."""
    bkg = border_median(image)
    signal = np.maximum(image - bkg, 0.0)
    smooth = gaussian_filter(signal, sigma=CENTER_SMOOTH_SIGMA)
    ny, nx = image.shape
    cx0, cy0 = (nx - 1) / 2.0, (ny - 1) / 2.0
    yy, xx = np.indices(image.shape)
    allowed = (
        (np.abs(xx - cx0) <= CENTER_SEARCH_FRACTION * nx) &
        (np.abs(yy - cy0) <= CENTER_SEARCH_FRACTION * ny)
    )
    search = np.where(allowed, smooth, -np.inf)
    py, px = np.unravel_index(np.argmax(search), image.shape)
    r2 = (xx - px)**2 + (yy - py)**2
    local = r2 <= CENTER_CENTROID_RADIUS_PX**2
    local_signal = signal[local]
    peak = max(float(smooth[py, px]), 1e-12)
    weights_local = np.maximum(local_signal - 0.02 * peak, 0.0)
    if weights_local.sum() <= 0:
        return float(px), float(py)
    cx = float(np.sum(xx[local] * weights_local) / weights_local.sum())
    cy = float(np.sum(yy[local] * weights_local) / weights_local.sum())
    return cx, cy


def estimate_all_centers_by_registration(stack: np.ndarray) -> np.ndarray:
    """Estimate per-frame PSF centers using robust intensity centroids.

    A global intensity centroid is less likely than a brightest-pixel method
    to jump onto an outer ring at large defocus. A broad circular ROI keeps
    noise and edge background from dominating. This treats each frame's global
    image translation as a nuisance parameter; it does not fit tip/tilt.
    """
    nframes, ny, nx = stack.shape
    yy, xx = np.indices((ny, nx))
    cx0, cy0 = (nx - 1) / 2.0, (ny - 1) / 2.0
    radius = np.sqrt((xx - cx0)**2 + (yy - cy0)**2)
    roi = radius <= 0.47 * min(nx, ny)
    centers = []
    for image in stack:
        bkg = border_median(image)
        border = np.concatenate([
            image[:8, :].ravel(), image[-8:, :].ravel(),
            image[:, :8].ravel(), image[:, -8:].ravel()
        ])
        noise_sigma = 1.4826 * float(np.median(np.abs(border - np.median(border))))
        signal = np.maximum(image - bkg - 2.0 * noise_sigma, 0.0)
        signal = gaussian_filter(signal, sigma=CENTER_SMOOTH_SIGMA)
        weights = np.where(roi, signal, 0.0)
        total = float(weights.sum())
        if total <= 1e-12:
            # Fallback to smoothed local maximum near crop center.
            allowed = radius <= 0.40 * min(nx, ny)
            py, px = np.unravel_index(np.argmax(np.where(allowed, signal, -np.inf)), image.shape)
            centers.append([float(px), float(py)])
        else:
            centers.append([
                float(np.sum(weights * xx) / total),
                float(np.sum(weights * yy) / total),
            ])
    return np.asarray(centers, dtype=float)

def normalize_measured_stack(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Subtract each frame's residual border background; preserve inter-frame scale."""
    corrected = stack.copy()
    backgrounds = []
    for i in range(len(stack)):
        b = border_median(stack[i])
        backgrounds.append(b)
        corrected[i] -= b
    positive = corrected[corrected > 0]
    if positive.size == 0:
        raise ValueError("No positive signal remains after border-background subtraction.")
    common_scale = float(np.percentile(positive, 99.8))
    if not np.isfinite(common_scale) or common_scale <= 0:
        common_scale = float(np.max(positive))
    return corrected / common_scale, np.asarray(backgrounds), common_scale


# ======================== MODEL (same scaled-Fresnel method) ========================

def prepare_pupil_terms(pupil_diameter_mm: float, coeffs: dict[str, float], n_pupil: int):
    """Prepare pupil mask/Zernike phase once for all 11 planes (same as generator)."""
    wavelength_m = WAVELENGTH_NM * 1e-9
    pupil_window_m = PUPIL_WINDOW_MM * 1e-3
    pupil_diameter_m = pupil_diameter_mm * 1e-3
    if pupil_diameter_m <= 0 or pupil_diameter_m >= pupil_window_m:
        raise ValueError("Pupil diameter must be positive and smaller than pupil window.")
    if n_pupil < 256 or n_pupil % 2:
        raise ValueError("N_PUPIL_FIT should be an even integer >= 256.")

    dx_p = pupil_window_m / n_pupil
    coords = (np.arange(n_pupil) - n_pupil // 2) * dx_p
    Xp, Yp = np.meshgrid(coords, coords, indexing="xy")
    xp_rel = Xp - DIAPHRAGM_OFFSET_XY_MM[0] * 1e-3
    yp_rel = Yp - DIAPHRAGM_OFFSET_XY_MM[1] * 1e-3
    rho_ap = np.sqrt(xp_rel**2 + yp_rel**2) / (pupil_diameter_m / 2.0)
    aperture = (rho_ap <= 1.0)
    rho_z = np.sqrt(Xp**2 + Yp**2) / (pupil_diameter_m / 2.0)
    theta_z = np.arctan2(Yp, Xp)
    phase_waves = zernike_phase_waves(rho_z, theta_z, coeffs)
    phase_waves = np.where(aperture, phase_waves, 0.0)
    r2 = Xp**2 + Yp**2
    fx = np.fft.fftshift(np.fft.fftfreq(n_pupil, d=dx_p))
    return aperture, phase_waves, r2, dx_p, fx


def propagate_prepared_plane(
    camera_distance_mm: float,
    reference_focus_mm: float,
    aperture: np.ndarray,
    phase_waves: np.ndarray,
    r2: np.ndarray,
    dx_p: float,
    fx: np.ndarray,
    n_pupil: int,
) -> np.ndarray:
    """Same scaled single-FFT Fresnel intensity propagation as the supplied generator."""
    wavelength_m = WAVELENGTH_NM * 1e-9
    z_m = camera_distance_mm * 1e-3
    reference_m = reference_focus_mm * 1e-3
    pixel_pitch_m = CAMERA_PIXEL_UM * 1e-6
    if z_m <= 0:
        raise ValueError("Camera distance must remain positive.")

    k = 2.0 * np.pi / wavelength_m
    # Diagnostic sign reversal: camera distance z_m still increases with frame index,
    # but the quadratic residual phase is opposite to the supplied generator.
    # Original: +0.5*k*(1/z - 1/reference)*r^2
    # This test: -0.5*k*(1/z - 1/reference)*r^2
    residual_defocus_phase = -0.5 * k * (1.0 / z_m - 1.0 / reference_m) * r2
    pupil_field = aperture.astype(np.complex128) * np.exp(
        1j * (2.0 * np.pi * phase_waves + residual_defocus_phase)
    )
    spectrum = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil_field)))
    x_out = wavelength_m * z_m * fx
    dx_out = float(x_out[1] - x_out[0])
    intensity_high_res = np.abs(spectrum * dx_p**2 / (wavelength_m * z_m))**2

    camera_centers = (np.arange(OUTPUT_PIXELS) - (OUTPUT_PIXELS - 1) / 2.0) * pixel_pitch_m
    sub = max(1, int(PIXEL_INTEGRATION_SAMPLES))
    sub_offsets = ((np.arange(sub) + 0.5) / sub - 0.5) * pixel_pitch_m
    center_index = n_pupil // 2
    intensity_camera = np.zeros((OUTPUT_PIXELS, OUTPUT_PIXELS), dtype=np.float64)
    # Same 3x3 (by default) pixel-area averaging as in the supplied generator.
    for dy in sub_offsets:
        yq = camera_centers + dy
        iy = center_index + yq / dx_out
        for dx in sub_offsets:
            xq = camera_centers + dx
            ix = center_index + xq / dx_out
            IX, IY = np.meshgrid(ix, iy, indexing="xy")
            sampled = map_coordinates(
                intensity_high_res, [IY, IX], order=1,
                mode="constant", cval=0.0, prefilter=False
            )
            intensity_camera += sampled
    intensity_camera /= float(sub * sub)
    return intensity_camera


def simulate_stack(params: np.ndarray, centers_xy: np.ndarray) -> tuple[np.ndarray, dict]:
    """Generate all frames; pupil grid and Zernike phase are computed once per fit evaluation."""
    idx = 0
    camera_first_mm = float(params[idx]); idx += 1
    if FIT_PUPIL_DIAMETER:
        pupil_diameter_mm = float(params[idx]); idx += 1
    else:
        pupil_diameter_mm = float(PUPIL_DIAMETER_FIXED_MM)
    coeffs = {name: 0.0 for name in [
        "tilt_x", "tilt_y", "defocus_Z20", "astigmatism_0_90", "astigmatism_45",
        "coma_x", "coma_y", "trefoil_x", "trefoil_y", "spherical_Z40",
        "secondary_astig_0_90", "secondary_astig_45", "quadrafoil_x", "quadrafoil_y",
        "secondary_spherical_Z60"
    ]}
    for name in FIT_COEFFICIENTS:
        coeffs[name] = float(params[idx]); idx += 1
    if FIT_GAUSSIAN_BLUR:
        gaussian_blur_sigma_px = float(params[idx]); idx += 1
    else:
        gaussian_blur_sigma_px = 0.0

    centers_used = np.asarray(centers_xy, dtype=float)
    if FIT_FRAME_CENTER_CORRECTIONS:
        n_center_values = 2 * len(FRAME_OFFSETS_MM)
        center_corrections = np.asarray(params[idx:idx + n_center_values], dtype=float).reshape(-1, 2)
        centers_used = centers_used + center_corrections

    aperture, phase_waves, r2, dx_p, fx = prepare_pupil_terms(
        pupil_diameter_mm, coeffs, N_PUPIL_FIT
    )
    all_frames = []
    centre_pix = (OUTPUT_PIXELS - 1) / 2.0
    for frame_index, frame_offset in enumerate(FRAME_OFFSETS_MM):
        camera_z_mm = camera_first_mm + float(frame_offset)
        # The generator's ideal wavefront reference remains fixed; actual camera
        # plane distance is a fitted parameter plus the known stage offset.
        image = propagate_prepared_plane(
            camera_distance_mm=camera_z_mm,
            reference_focus_mm=REFERENCE_FOCUS_MM,
            aperture=aperture,
            phase_waves=phase_waves,
            r2=r2,
            dx_p=dx_p,
            fx=fx,
            n_pupil=N_PUPIL_FIT,
        )
        if gaussian_blur_sigma_px > 1e-8:
            image = gaussian_filter(image, sigma=gaussian_blur_sigma_px, mode="constant", cval=0.0)
        if ESTIMATE_AND_ACCOUNT_FOR_FRAME_CENTERS:
            cx, cy = centers_used[frame_index]
            image = ndi_shift(
                image,
                shift=(cy - centre_pix, cx - centre_pix),
                order=1, mode="constant", cval=0.0, prefilter=False
            )
        all_frames.append(image)
    return np.asarray(all_frames), {"camera_distance_first_frame_mm": camera_first_mm,
                                   "camera_distance_last_frame_mm": camera_first_mm + float(FRAME_OFFSETS_MM[-1]),
                                   "pupil_diameter_mm": pupil_diameter_mm,
                                   "gaussian_blur_sigma_px": gaussian_blur_sigma_px,
                                   "frame_centers_xy_px": centers_used.tolist(),
                                   **coeffs}

def fit_common_gain_and_residual(model: np.ndarray, data: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit one common nonnegative gain; exposure is the same across frames."""
    m = model.ravel()
    d = data.ravel()
    denom = float(np.dot(m, m))
    gain = max(0.0, float(np.dot(m, d)) / denom) if denom > 0 else 1.0
    residual = gain * model - data
    # Mildly downweight the extreme corners if they may contain crop/padding artefacts.
    return gain, residual


def main():
    if not FIT_COEFFICIENTS:
        raise ValueError("Choose at least one Zernike coefficient in FIT_COEFFICIENTS.")
    path = locate_input()
    print(f"Input stack: {path}")
    measured_raw = load_stack(path)
    if measured_raw.shape[0] != len(FRAME_OFFSETS_MM):
        raise ValueError("Frame count does not match FRAME_OFFSETS_MM.")
    data, removed_backgrounds, data_scale = normalize_measured_stack(measured_raw)
    centres = estimate_all_centers_by_registration(measured_raw)

    print(f"Stack shape: {measured_raw.shape}; frame offsets: {FRAME_OFFSETS_MM.tolist()} mm")
    print(f"Measured common intensity normalization: {data_scale:.6g}")
    print("Estimated per-frame centers (x, y), in pixels:")
    for i, (zoff, center) in enumerate(zip(FRAME_OFFSETS_MM, centres)):
        print(f"  frame {i:02d}, offset {zoff:+.1f} mm: ({center[0]:.2f}, {center[1]:.2f})")
    print(f"Removed border medians (original image units): {np.array2string(removed_backgrounds, precision=3)}")
    print(f"Reference focus in supplied generator: {REFERENCE_FOCUS_MM:.3f} mm")
    print(f"Fitted parameter: camera distance for FIRST frame, bounds={CAMERA_DISTANCE_FIRST_FRAME_BOUNDS_MM} mm")
    print(f"Frame offsets increase with page index: {FRAME_OFFSETS_MM.tolist()} mm")
    print(f"Pupil diameter is fixed at {PUPIL_DIAMETER_FIXED_MM:.3f} mm (not fitted).")
    if FIT_GAUSSIAN_BLUR:
        print(f"Fitting global Gaussian blur sigma in pixels, bounds={GAUSSIAN_BLUR_SIGMA_BOUNDS_PX}.")

    # Initial parameter vector and bounds.
    x0 = [CAMERA_DISTANCE_FIRST_FRAME_START_MM]
    lower = [CAMERA_DISTANCE_FIRST_FRAME_BOUNDS_MM[0]]
    upper = [CAMERA_DISTANCE_FIRST_FRAME_BOUNDS_MM[1]]
    scales = [2.0]
    if FIT_PUPIL_DIAMETER:
        x0.append(PUPIL_DIAMETER_START_MM)
        lower.append(PUPIL_DIAMETER_BOUNDS_MM[0])
        upper.append(PUPIL_DIAMETER_BOUNDS_MM[1])
        scales.append(4.0)
    for name in FIT_COEFFICIENTS:
        x0.append(COEFFICIENT_START_WAVES.get(name, 0.0))
        lo, hi = COEFFICIENT_BOUNDS_WAVES.get(name, (-1.5, 1.5))
        lower.append(lo); upper.append(hi)
        scales.append(0.5)
    if FIT_GAUSSIAN_BLUR:
        x0.append(GAUSSIAN_BLUR_SIGMA_START_PX)
        lower.append(GAUSSIAN_BLUR_SIGMA_BOUNDS_PX[0])
        upper.append(GAUSSIAN_BLUR_SIGMA_BOUNDS_PX[1])
        scales.append(0.25)

    # Append per-frame subpixel center corrections as nuisance parameters.
    optical_parameter_count = len(x0)
    if FIT_FRAME_CENTER_CORRECTIONS and ESTIMATE_AND_ACCOUNT_FOR_FRAME_CENTERS:
        n_center_values = 2 * len(FRAME_OFFSETS_MM)
        x0.extend([0.0] * n_center_values)
        lower.extend([-CENTER_CORRECTION_BOUND_PX] * n_center_values)
        upper.extend([+CENTER_CORRECTION_BOUND_PX] * n_center_values)
        scales.extend([CENTER_CORRECTION_SCALE_PX] * n_center_values)
    x0 = np.asarray(x0, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    x_scale = np.asarray(scales, dtype=float)

    # Data residuals are normalized by a single scale across the entire stack;
    # frames are not independently normalized, since the exposure was identical.
    objective_calls = {"n": 0, "last_gain": 1.0, "last_params": None}
    start_time = time.time()

    def residual_vector(params):
        model, full_params = simulate_stack(params, centres)
        gain, residual = fit_common_gain_and_residual(model, data)
        objective_calls["n"] += 1
        objective_calls["last_gain"] = gain
        objective_calls["last_params"] = full_params
        if objective_calls["n"] == 1 or objective_calls["n"] % 10 == 0:
            rms = float(np.sqrt(np.mean(residual**2)))
            print(f"Evaluation {objective_calls['n']:4d}: RMS residual={rms:.6f}, "
                  f"first-frame camera distance={params[0]:.4f} mm, gain={gain:.6g}")
        image_residual = residual.ravel()
        if FIT_FRAME_CENTER_CORRECTIONS and ESTIMATE_AND_ACCOUNT_FOR_FRAME_CENTERS:
            center_delta = params[optical_parameter_count:]
            # Weak prior discourages large shifts unless the image data support them.
            center_prior = CENTER_CORRECTION_PRIOR_WEIGHT * center_delta
            return np.concatenate([image_residual, center_prior])
        return image_residual

    print("\nStarting robust least-squares fit with jointly refined subpixel frame centers and a global Gaussian blur width. This may take a while.")
    result = least_squares(
        residual_vector,
        x0=x0,
        bounds=(lower, upper),
        x_scale=x_scale,
        method="trf",
        loss=LOSS,
        f_scale=F_SCALE,
        max_nfev=MAX_NFEV,
        verbose=VERBOSE,
        diff_step=1e-3,
    )
    elapsed = time.time() - start_time

    best_model, best_full = simulate_stack(result.x, centres)
    centres_fitted = np.asarray(best_full.get("frame_centers_xy_px", centres), dtype=float)

    # Final translation-only registration, with optical coefficients held fixed.
    # Each frame is aligned directly against its measured image using the full
    # intensity residual. Positive dx/dy moves the simulated model right/up.
    postfit_alignment_corrections = np.zeros((len(FRAME_OFFSETS_MM), 2), dtype=float)
    if POSTFIT_FRAME_ALIGNMENT:
        initial_gain, _ = fit_common_gain_and_residual(best_model, data)
        aligned_model = best_model.copy()
        centre_pix = (OUTPUT_PIXELS - 1) / 2.0
        for frame_i in range(len(FRAME_OFFSETS_MM)):
            base = best_model[frame_i]
            target = data[frame_i]

            def frame_shift_residual(delta_xy):
                dx, dy = float(delta_xy[0]), float(delta_xy[1])
                shifted = ndi_shift(
                    base, shift=(dy, dx), order=3, mode="constant", cval=0.0,
                    prefilter=True
                )
                return (initial_gain * shifted - target).ravel()

            align_result = least_squares(
                frame_shift_residual,
                x0=np.zeros(2, dtype=float),
                bounds=([-POSTFIT_ALIGNMENT_BOUND_PX] * 2,
                        [POSTFIT_ALIGNMENT_BOUND_PX] * 2),
                method="trf", loss="soft_l1", f_scale=F_SCALE,
                max_nfev=80, x_scale=np.array([0.25, 0.25]),
            )
            dx, dy = map(float, align_result.x)
            postfit_alignment_corrections[frame_i] = [dx, dy]
            aligned_model[frame_i] = ndi_shift(
                base, shift=(dy, dx), order=3, mode="constant", cval=0.0,
                prefilter=True
            )
            centres_fitted[frame_i] += [dx, dy]
        best_model = aligned_model

    gain, residual = fit_common_gain_and_residual(best_model, data)
    fitted = gain * best_model
    rmse = float(np.sqrt(np.mean(residual**2)))

    # Save outputs.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / "measured_stack_bgcorrected_common_scale.npy", data.astype(np.float32))
    np.save(OUTPUT_DIR / "fitted_stack.npy", fitted.astype(np.float32))
    np.save(OUTPUT_DIR / "residual_stack.npy", residual.astype(np.float32))
    np.save(OUTPUT_DIR / "fitted_model_unscaled_stack.npy", best_model.astype(np.float32))

    result_dict = {
        "input_file": str(path),
        "fit_success": bool(result.success),
        "fit_message": str(result.message),
        "cost": float(result.cost),
        "rmse_common_normalized_scale": rmse,
        "common_intensity_gain": float(gain),
        "camera_distance_first_frame_mm": float(best_full["camera_distance_first_frame_mm"]),
        "camera_distance_middle_frame_mm": float(best_full["camera_distance_first_frame_mm"] + FRAME_OFFSETS_MM[len(FRAME_OFFSETS_MM)//2]),
        "camera_distance_last_frame_mm": float(best_full["camera_distance_last_frame_mm"]),
        "reference_focus_mm_from_generator": float(REFERENCE_FOCUS_MM),
        "frame_offsets_mm_from_first_frame": [float(v) for v in FRAME_OFFSETS_MM],
        "pupil_diameter_fixed_mm": float(best_full["pupil_diameter_mm"]),
        "fit_pupil_diameter": False,
        "gaussian_blur_sigma_px": float(best_full["gaussian_blur_sigma_px"]),
        "fit_gaussian_blur": bool(FIT_GAUSSIAN_BLUR),
        "coefficients_rms_waves": {name: float(best_full[name]) for name in FIT_COEFFICIENTS},
        # Keep only scalar Zernike coefficients here; frame_centers_xy_px is a
        # nested list and is saved separately below.
        "all_mode_coefficients_rms_waves": {
            k: float(v)
            for k, v in best_full.items()
            if k not in (
                "camera_distance_first_frame_mm",
                "camera_distance_last_frame_mm",
                "pupil_diameter_mm",
                "frame_centers_xy_px",
            )
            and np.isscalar(v)
        },
        "initial_frame_centers_xy_px": centres.tolist(),
        "frame_centers_xy_px": centres_fitted.tolist(),
        "frame_center_corrections_xy_px": (centres_fitted - centres).tolist(),
        "postfit_alignment_corrections_xy_px": postfit_alignment_corrections.tolist(),
        "postfit_frame_alignment_enabled": bool(POSTFIT_FRAME_ALIGNMENT),
        "postfit_alignment_bound_px": float(POSTFIT_ALIGNMENT_BOUND_PX),
        "removed_border_medians_original_units": removed_backgrounds.tolist(),
        "pupil_samples": int(N_PUPIL_FIT),
        "function_evaluations": int(result.nfev),
        "elapsed_seconds": float(elapsed),
    }
    (OUTPUT_DIR / "fit_results.json").write_text(json.dumps(result_dict, indent=2), encoding="utf-8")
    with (OUTPUT_DIR / "fit_coefficients.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "value", "units"])
        writer.writerow(["camera_distance_first_frame", result_dict["camera_distance_first_frame_mm"], "mm"])
        writer.writerow(["camera_distance_middle_frame", result_dict["camera_distance_middle_frame_mm"], "mm"])
        writer.writerow(["camera_distance_last_frame", result_dict["camera_distance_last_frame_mm"], "mm"])
        writer.writerow(["fixed_pupil_diameter", result_dict["pupil_diameter_fixed_mm"], "mm"])
        writer.writerow(["common_intensity_gain", gain, "arbitrary"])
        writer.writerow(["gaussian_blur_sigma", result_dict["gaussian_blur_sigma_px"], "camera pixels"])
        for name, value in result_dict["coefficients_rms_waves"].items():
            writer.writerow([name, value, "RMS waves at wavelength"])
        writer.writerow(["fit_RMSE", rmse, "common-normalized intensity units"])

    with (OUTPUT_DIR / "frame_centers.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_index", "relative_offset_mm", "center_x_px", "center_y_px", "removed_border_median"])
        for i, (offset, (cx, cy), bg) in enumerate(zip(FRAME_OFFSETS_MM, centres_fitted, removed_backgrounds)):
            writer.writerow([i, float(offset), float(cx), float(cy), float(bg)])

    # Comparison montage: rows = measured, fitted, residual; columns = z frames.
    fig, axes = plt.subplots(3, len(FRAME_OFFSETS_MM), figsize=(2.0 * len(FRAME_OFFSETS_MM), 6.4), squeeze=False)
    vmax = float(np.percentile(np.maximum(data, 0), 99.8))
    vmax = max(vmax, 1e-6)
    res_lim = max(float(np.percentile(np.abs(residual), 99.5)), 1e-5)
    for j, zoff in enumerate(FRAME_OFFSETS_MM):
        axes[0, j].imshow(data[j], origin="lower", cmap="inferno", vmin=0, vmax=vmax)
        axes[0, j].set_title(f"{zoff:+.0f} mm", fontsize=8)
        axes[1, j].imshow(fitted[j], origin="lower", cmap="inferno", vmin=0, vmax=vmax)
        axes[2, j].imshow(residual[j], origin="lower", cmap="coolwarm", vmin=-res_lim, vmax=res_lim)
        for r in range(3):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([])
    axes[0, 0].set_ylabel("Measured", fontsize=9)
    axes[1, 0].set_ylabel("Fitted", fontsize=9)
    axes[2, 0].set_ylabel("Residual", fontsize=9)
    fig.suptitle("{:} | ".format(IMAGE_NAME)+
        f"Zernike PSF fit | camera distance(first)={result_dict['camera_distance_first_frame_mm']:.3f} mm | "
        f"fixed D={result_dict['pupil_diameter_fixed_mm']:.2f} mm | RMSE={rmse:.4g}", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "measured_fit_residual_montage.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "measured_fit_residual_montage.pdf", bbox_inches="tight")
    # plt.close(fig)

    # Individual measured/model/residual frames, also useful for inspecting alignment.
    for i, zoff in enumerate(FRAME_OFFSETS_MM):
        fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
        ax[0].imshow(data[i], origin="lower", cmap="inferno", vmin=0, vmax=vmax)
        ax[0].set_title(f"Measured {zoff:+.0f} mm")
        ax[1].imshow(fitted[i], origin="lower", cmap="inferno", vmin=0, vmax=vmax)
        ax[1].set_title("Fitted model")
        ax[2].imshow(residual[i], origin="lower", cmap="coolwarm", vmin=-res_lim, vmax=res_lim)
        ax[2].set_title("Residual")
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"frame_{i:02d}_offset_{zoff:+.0f}mm.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print("\n======================= FIT RESULT =======================")
    print(f"Success: {result.success} | {result.message}")
    print(f"Camera distance for first frame (model plane): {result_dict['camera_distance_first_frame_mm']:.5f} mm")
    print(f"Camera distance for middle frame (model plane): {result_dict['camera_distance_middle_frame_mm']:.5f} mm")
    print(f"Camera distance for last frame (model plane): {result_dict['camera_distance_last_frame_mm']:.5f} mm")
    print(f"Fitted Gaussian blur sigma: {result_dict['gaussian_blur_sigma_px']:.4f} pixels")
    print(f"Reference focus held fixed at: {REFERENCE_FOCUS_MM:.5f} mm")
    print(f"Pupil diameter held fixed: {result_dict['pupil_diameter_fixed_mm']:.5f} mm")
    print("Fitted Zernike coefficients (RMS waves):")
    for name, value in result_dict["coefficients_rms_waves"].items():
        print(f"  {name:26s} {value:+.6f}")
    print(f"Common intensity gain: {gain:.7g}")
    print(f"Normalized RMSE: {rmse:.6g}")
    print(f"Function evaluations: {result.nfev}; elapsed: {elapsed:.1f} s")
    print(f"Results saved in: {OUTPUT_DIR.resolve()}")
    print("Refined frame centers (x, y) in pixels:")
    for i, (initial_xy, fitted_xy) in enumerate(zip(centres, centres_fitted)):
        delta = fitted_xy - initial_xy
        extra = postfit_alignment_corrections[i]
        print(f"  frame {i:02d} ({FRAME_OFFSETS_MM[i]:+.1f} mm): center=({fitted_xy[0]:.3f}, {fitted_xy[1]:.3f}) px; "
              f"total correction=({delta[0]:+.3f}, {delta[1]:+.3f}) px; "
              f"post-fit alignment=({extra[0]:+.3f}, {extra[1]:+.3f}) px")
    print("Review measured_fit_residual_montage.png and check that residuals do not show systematic rings or lobes.")


if __name__ == "__main__":
    main()
