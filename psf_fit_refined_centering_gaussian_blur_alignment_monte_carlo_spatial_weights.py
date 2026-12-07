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
import os
import seaborn as sns
import shutil
from datetime import datetime

# ============================= USER SETTINGS =============================

# DATA_ROOT = Path(r"C:\Users\lab\Documents\Data\2026-10-21_PSF-L1509-flip")
# DATA_ROOT = Path(r"C:\Users\lab\Documents\Data\2026-11-16_PSF-L1509-multi")
DATA_ROOT = Path(r"C:\Users\lab\Documents\Data\2026-11-18_PSF-AC254-150-B-ML")
# IMAGE_NAME = "L1509_CurvedToPinhole_multi_z_cropped_bgsub_128x128.tiff"
# IMAGE_NAME = "L1509_CurvedToPinhole_multi_z_cropped_128x128.tiff"
# IMAGE_NAME = "L1509_CurvedToCamera_multi_z_cropped_128x128.tiff"
# IMAGE_NAME = "L1509_CurvedToPinhole-LensTilt5deg_multi_z_cropped_128x128.tiff"
# IMAGE_NAME = "L1509_CurvedToPinhole-LensTilt2deg_multi_z_cropped_128x128.tiff"
# IMAGE_NAME = "CurvedToPinhole-dist488mm_multi_z_cropped_bgsub_128x128.tiff"
# IMAGE_NAME = "CurvedToCamera-dist488mm_multi_z_cropped_bgsub_128x128.tiff"
# IMAGE_NAME = "CurvedToPinhole-dist298mm_multi_z_cropped_bgsub_128x128.tiff"
# IMAGE_NAME = "CurvedToCamera-dist298mm_multi_z_cropped_bgsub_128x128.tiff"
# IMAGE_NAME = "CurvedToPinhole-dist204mm_multi_z_cropped_bgsub_128x128.tiff"
# IMAGE_NAME = "CurvedToCamera-dist205mm_multi_z_cropped_bgsub_128x128.tiff"
IMAGE_NAME = "CurvedToPinhole-dist305mm_multi_z_cropped_bgsub_128x128.tiff"
# If the stack is elsewhere, replace with a full path, e.g.:
# IMAGE_FILE = Path(r"C:\...\L1509_CurvedToPinhole_multi_z_cropped_bgsub_128x128.tiff")
IMAGE_FILE: Path | None = None
SELECTED_FRAMES = range(12)
OUTPUT_DIR = Path("zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_" + IMAGE_NAME.split('_multi')[0])

# Reuse the final per-frame centers from a previous fit_results.json.
# Put fit_results.json beside this script, or set ALIGNMENT_JSON_FILE explicitly.
USE_FIXED_POSTFIT_ALIGNMENT_FROM_JSON = True
# ALIGNMENT_JSON_FILE = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_reversed_defocus_phase_refined_centering_gaussian_blurL1509_CurvedToPinhole_CRLB_corrected\fit_results.json").with_name("fit_results.json")
# ALIGNMENT_JSON_FILE = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_reversed_defocus_phase_refined_centering_gaussian_blurL1509_CurvedToCamera_CRLB_corrected\fit_results.json").with_name("fit_results.json")
ALIGNMENT_JSON_FILE = Path(r"")

# Values copied from the supplied PSF generator.
WAVELENGTH_NM = 540.0
# FOCAL_LENGTH_MM = 100.0       # recorded for reference; propagation uses reference focus below
FOCAL_LENGTH_MM = 150.0       # recorded for reference; propagation uses reference focus below
# OBJECT_DISTANCE_MM = 340.0    # copied from supplied generator
OBJECT_DISTANCE_MM = int(IMAGE_NAME.split('dist')[1].split('mm')[0])
# REFERENCE_FOCUS_MM = 140.0    # copied from supplied generator's IMAGE_DISTANCE_MM
REFERENCE_FOCUS_MM = 1/(1/FOCAL_LENGTH_MM - 1/OBJECT_DISTANCE_MM)
CAMERA_PIXEL_UM = 5.5
OUTPUT_PIXELS = 128
PUPIL_WINDOW_MM = 32.0
N_PUPIL_FIT = 384             # fast fit grid; try 768 or 1024 to validate final result
PIXEL_INTEGRATION_SAMPLES = 3

# Pages are assumed ordered z000, z001, ..., z010. Each step moves the camera
# 1 mm farther from the lens. This avoids silently treating page 0 as -5 mm.
# FRAME_OFFSETS_MM = np.arange(0.0, 11.0, 1.0)
FRAME_OFFSETS_MM = np.arange(0.0, 12.0, 1.0)[SELECTED_FRAMES]

# Fit the lens-camera distance for page 0. If page 5 is expected to be near
# focus at about 140 mm, a sensible initial value is 135 mm.
# DELTA = 3.2
DELTA = 1.8 #for curved to pinhole
# DELTA =3.5
DELTA_LIM = 2. #for curved to pinhole
# CAMERA_DISTANCE_FIRST_FRAME_START_MM = REFERENCE_FOCUS_MM-DELTA
CAMERA_DISTANCE_FIRST_FRAME_START_MM = REFERENCE_FOCUS_MM-DELTA
# CAMERA_DISTANCE_FIRST_FRAME_START_MM = 121.90
# CAMERA_DISTANCE_FIRST_FRAME_BOUNDS_MM = (REFERENCE_FOCUS_MM-DELTA-DELTA_LIM, REFERENCE_FOCUS_MM-DELTA+DELTA_LIM)
CAMERA_DISTANCE_FIRST_FRAME_BOUNDS_MM = (CAMERA_DISTANCE_FIRST_FRAME_START_MM-DELTA_LIM, CAMERA_DISTANCE_FIRST_FRAME_START_MM+DELTA_LIM)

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
    "astigmatism_0_90",
    "astigmatism_45",
    "coma_x",
    "coma_y",
    "trefoil_x",
    "trefoil_y",
    "secondary_astig_0_90",
    "secondary_astig_45",
    "quadrafoil_x",
    "quadrafoil_y",
    "secondary_spherical_Z60",
]
COEFFICIENT_START_WAVES = {
    "spherical_Z40": .5,
    "astigmatism_0_90": 0.,
    "astigmatism_45": 0.,
    "coma_x": -0.,
    "coma_y": -0.,
    "trefoil_x": 0.,
    "trefoil_y": 0.,
    "secondary_astig_0_90": 0.,
    "secondary_astig_45": 0.,
    "quadrafoil_x": 0.,
    "quadrafoil_y": 0.,
    "secondary_spherical_Z60": 0.,

}

RAND_START = True
INIT_RANDOM_FACTOR = 0.05
if RAND_START: 
    for c in COEFFICIENT_START_WAVES.keys():
        print('COEFFICIENT_START_WAVES {:} set to random value.'.format(c))
        COEFFICIENT_START_WAVES[c] += INIT_RANDOM_FACTOR * 2 * (np.random.rand()-0.5)
        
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
    # "secondary_spherical_Z60": (-1.5, 1.5),
    "secondary_spherical_Z60": (-1., 1.),
    "defocus_Z20": (-1.0, 1.0),
    "tilt_x": (-1.0, 1.0),
    "tilt_y": (-1.0, 1.0),
}

# Robust least-squares settings. Reduce MAX_NFEV if you want a quicker first fit.
LOSS = "soft_l1"
F_SCALE = 0.025                 # residual scale in units of common normalized signal
MAX_NFEV = 100
VERBOSE = 2

# ================= MONTE CARLO / PERTURBATION UNCERTAINTIES =================
# The Monte Carlo refits use the same robust LOSS/F_SCALE as the main fit.
RUN_MONTE_CARLO = False
MC_N_REALIZATIONS = 50          # increase to 100-300 for final uncertainty estimates
MC_RANDOM_SEED = 20261112
MC_MAX_NFEV = 100
MC_RESIDUAL_BOOTSTRAP = True    # spatial block-bootstrap measured-fit residuals within each frame
MC_RESIDUAL_BLOCK_SIZE = 8      # pixels; preserves local residual correlation within each block
# Set these from independent calibration/registration measurements. Zero means
# that this particular source of uncertainty is not included.
MC_CENTER_SIGMA_PX = 0.0        # 1-sigma uncertainty in each frame's x and y center [pixels]
MC_AXIAL_SIGMA_MM = 0.0         # 1-sigma independent frame-position uncertainty [mm]

# Set to False only if you have externally fixed/registered every PSF center.
ESTIMATE_AND_ACCOUNT_FOR_FRAME_CENTERS = True
CENTER_SMOOTH_SIGMA = 2.0
CENTER_SEARCH_FRACTION = 0.45   # search near the crop center, robust to distant noise pixels
CENTER_CENTROID_RADIUS_PX = 12.0

# Fit one global Gaussian blur width applied to each simulated intensity PSF.
# Sigma is in camera pixels; this is a phenomenological smoothing term, not
# by itself a proof that source incoherence is the cause.
FIT_GAUSSIAN_BLUR = True
GAUSSIAN_BLUR_SIGMA_START_PX = 1.
GAUSSIAN_BLUR_SIGMA_BOUNDS_PX = (0.0, 1.5)

# Refine the initial center estimates jointly with the optical fit. Each frame
# gets a subpixel (x,y) correction bounded to a small neighborhood.
FIT_FRAME_CENTER_CORRECTIONS = False  # fixed centers are loaded from the previous JSON
CENTER_CORRECTION_BOUND_PX = 6.0
CENTER_CORRECTION_SCALE_PX = 0.35
CENTER_CORRECTION_PRIOR_WEIGHT = 0.0005  # very weak regularization; let data correct frame-specific drift

# After the optical fit, independently fine-register every simulated frame to its
# measured counterpart. This catches residual offsets (e.g. a systematic shift at +6 mm).
POSTFIT_FRAME_ALIGNMENT = False  # do not optimize/apply the same alignment a second time
POSTFIT_ALIGNMENT_BOUND_PX = 10.0

# ================= SPATIAL FIT WEIGHTING =================

USE_SPATIAL_WEIGHTING = True

# Signal weighting:
# 0 = no signal weighting
# 0.5 = moderate
# 1 = proportional to signal
SIGNAL_WEIGHT_EXPONENT = 0.8

# Central-region weighting
CENTRAL_WEIGHT_STRENGTH = 1.0
CENTRAL_WEIGHT_SIGMA_PX = 20.0

# Avoid giving zero weight to background pixels
MIN_WEIGHT = 0.05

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
    stack = np.squeeze(stack)[SELECTED_FRAMES,:,:]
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

def calculate_spatial_weights(data, centers):
    """
    Calculate spatial weights for the measured PSF stack.

    Combines:
    - signal-dependent weighting
    - additional weighting of the central PSF region

    Each frame is normalized to have mean weight = 1.
    """

    nframes, ny, nx = data.shape

    yy, xx = np.indices((ny, nx))
    weights = np.zeros_like(data, dtype=float)

    for i in range(nframes):

        # Positive measured signal
        signal = np.maximum(data[i], 0.0)

        # Normalize signal to its maximum
        signal_norm = signal / max(np.max(signal), 1e-12)

        # Signal-dependent weighting
        signal_weights = (
            MIN_WEIGHT
            + (1.0 - MIN_WEIGHT)
            * signal_norm**SIGNAL_WEIGHT_EXPONENT
        )

        # Radial distance from measured PSF center
        cx, cy = centers[i]
        radius_squared = (xx - cx)**2 + (yy - cy)**2

        # Gaussian central weighting
        central_weights = (
            1.0
            + CENTRAL_WEIGHT_STRENGTH
            * np.exp(
                -radius_squared
                / (2.0 * CENTRAL_WEIGHT_SIGMA_PX**2)
            )
        )

        # Combined weighting
        frame_weights = signal_weights * central_weights

        # Normalize the average weight to one
        frame_weights /= np.mean(frame_weights)

        weights[i] = frame_weights
    return weights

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


def simulate_stack(
    params: np.ndarray,
    centers_xy: np.ndarray,
    frame_offsets_mm: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate all frames; optionally use perturbed per-frame axial offsets."""
    offsets = FRAME_OFFSETS_MM if frame_offsets_mm is None else np.asarray(frame_offsets_mm, dtype=float)
    if offsets.shape != FRAME_OFFSETS_MM.shape:
        raise ValueError("frame_offsets_mm must have the same shape as FRAME_OFFSETS_MM")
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
    for frame_index, frame_offset in enumerate(offsets):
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
                                   "camera_distance_last_frame_mm": camera_first_mm + float(offsets[-1]),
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

def run_monte_carlo_uncertainty(
    best_params: np.ndarray,
    best_model: np.ndarray,
    data: np.ndarray,
    centers: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    x_scale: np.ndarray,
    output_dir: Path,
) -> dict | None:
    """Bootstrap residuals and perturb frame geometry, refitting with soft_l1.

    The residual bootstrap samples spatial blocks from each frame's residual
    image, approximately preserving local pixel correlations within each block.
    Center/axial perturbations are independent Gaussian errors with user-specified
    1-sigma values. Choose the block size based on the residual correlation length.
    """
    if not RUN_MONTE_CARLO:
        return None

    n_mc = int(MC_N_REALIZATIONS)
    if n_mc < 2:
        raise ValueError("MC_N_REALIZATIONS must be at least 2")

    rng = np.random.default_rng(MC_RANDOM_SEED)
    base_gain, base_residual = fit_common_gain_and_residual(best_model, data)
    baseline_fitted = base_gain * best_model
    parameter_names = get_fit_parameter_names()
    samples = np.full((n_mc, len(best_params)), np.nan, dtype=float)
    costs = np.full(n_mc, np.nan, dtype=float)
    successes = np.zeros(n_mc, dtype=bool)

    print("\n========== MONTE CARLO / PERTURBATION ANALYSIS ==========")
    print(f"Realizations: {n_mc}; residual bootstrap: {MC_RESIDUAL_BOOTSTRAP}")
    print(f"Center perturbation sigma: {MC_CENTER_SIGMA_PX:g} px")
    print(f"Axial-position perturbation sigma: {MC_AXIAL_SIGMA_MM:g} mm")
    if not MC_RESIDUAL_BOOTSTRAP and MC_CENTER_SIGMA_PX == 0 and MC_AXIAL_SIGMA_MM == 0:
        print("WARNING: all perturbations are disabled; realizations will be identical.")

    # Residuals are data - fitted model for generating synthetic observations.
    residual_for_bootstrap = -np.asarray(base_residual, dtype=float)
    residual_for_bootstrap = residual_for_bootstrap - np.mean(
        residual_for_bootstrap, axis=(1, 2), keepdims=True
    )

    for mc_i in range(n_mc):
        if MC_RESIDUAL_BOOTSTRAP:
            noise = np.empty_like(residual_for_bootstrap)
            block = max(1, int(MC_RESIDUAL_BLOCK_SIZE))
            ny, nx = data.shape[1:]
            block_y, block_x = min(block, ny), min(block, nx)
            for frame_i in range(data.shape[0]):
                source = residual_for_bootstrap[frame_i]
                destination = np.empty((ny, nx), dtype=float)
                for y_dest in range(0, ny, block_y):
                    for x_dest in range(0, nx, block_x):
                        h = min(block_y, ny - y_dest)
                        w = min(block_x, nx - x_dest)
                        y_src = int(rng.integers(0, ny - h + 1))
                        x_src = int(rng.integers(0, nx - w + 1))
                        destination[y_dest:y_dest + h, x_dest:x_dest + w] = (
                            source[y_src:y_src + h, x_src:x_src + w]
                        )
                noise[frame_i] = destination
        else:
            noise = np.zeros_like(data)

        synthetic_data = baseline_fitted + noise

        if MC_CENTER_SIGMA_PX > 0:
            centers_mc = centers + rng.normal(
                0.0, MC_CENTER_SIGMA_PX, size=centers.shape
            )
        else:
            centers_mc = np.asarray(centers, dtype=float).copy()

        if MC_AXIAL_SIGMA_MM > 0:
            offsets_mc = FRAME_OFFSETS_MM + rng.normal(
                0.0, MC_AXIAL_SIGMA_MM, size=FRAME_OFFSETS_MM.shape
            )
        else:
            offsets_mc = FRAME_OFFSETS_MM.copy()

        def mc_residual_vector(params):
            model_mc, _ = simulate_stack(
                params, centers_mc, frame_offsets_mm=offsets_mc
            )
            _, residual_mc = fit_common_gain_and_residual(model_mc, synthetic_data)
            image_residual = residual_mc.ravel()
            if FIT_FRAME_CENTER_CORRECTIONS and ESTIMATE_AND_ACCOUNT_FOR_FRAME_CENTERS:
                center_delta = params[len(best_params) - 2 * len(FRAME_OFFSETS_MM):]
                center_prior = CENTER_CORRECTION_PRIOR_WEIGHT * center_delta
                return np.concatenate([image_residual, center_prior])
            return image_residual

        try:
            mc_result = least_squares(
                mc_residual_vector,
                x0=np.asarray(best_params, dtype=float),
                bounds=(lower_bounds, upper_bounds),
                x_scale=x_scale,
                method="trf",
                loss=LOSS,
                f_scale=F_SCALE,
                max_nfev=MC_MAX_NFEV,
                verbose=0,
                diff_step=1e-3,
            )
            samples[mc_i] = mc_result.x
            costs[mc_i] = 2.0 * mc_result.cost
            successes[mc_i] = bool(mc_result.success and np.isfinite(mc_result.x).all())
        except Exception as exc:
            print(f"Monte Carlo realization {mc_i + 1}/{n_mc} failed: {exc}")

        if (mc_i + 1) % max(1, n_mc // 10) == 0 or mc_i == 0:
            print(f"  Completed {mc_i + 1}/{n_mc}; successful fits: {successes[:mc_i + 1].sum()}")

    valid = successes & np.isfinite(samples).all(axis=1)
    valid_samples = samples[valid]
    if len(valid_samples) < 2:
        raise RuntimeError(
            f"Only {len(valid_samples)} successful Monte Carlo fits; "
            "cannot estimate parameter uncertainties."
        )

    means = np.mean(valid_samples, axis=0)
    stds = np.std(valid_samples, axis=0, ddof=1)
    ci_low, ci_high = np.percentile(valid_samples, [2.5, 97.5], axis=0)
    baseline = np.asarray(best_params, dtype=float)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "monte_carlo_parameter_samples.npy", valid_samples)
    np.save(output_dir / "monte_carlo_parameter_correlation.npy", np.corrcoef(valid_samples, rowvar=False))

    with (output_dir / "monte_carlo_uncertainties.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "parameter", "best_fit", "mc_mean", "mc_std_1sigma",
            "ci_2.5_percentile", "ci_97.5_percentile", "relative_std_percent"
        ])
        for i, name in enumerate(parameter_names):
            rel = 100.0 * stds[i] / abs(baseline[i]) if abs(baseline[i]) > 1e-15 else np.nan
            writer.writerow([name, baseline[i], means[i], stds[i], ci_low[i], ci_high[i], rel])

    summary = {
        "method": "per-frame residual bootstrap plus independent Gaussian center/axial perturbations",
        "loss": LOSS,
        "f_scale": float(F_SCALE),
        "requested_realizations": n_mc,
        "successful_realizations": int(valid.sum()),
        "random_seed": int(MC_RANDOM_SEED),
        "residual_bootstrap_enabled": bool(MC_RESIDUAL_BOOTSTRAP),
        "residual_block_size_px": int(MC_RESIDUAL_BLOCK_SIZE),
        "center_sigma_px": float(MC_CENTER_SIGMA_PX),
        "axial_sigma_mm": float(MC_AXIAL_SIGMA_MM),
        "parameter_names": parameter_names,
        "best_fit": baseline.tolist(),
        "mean": means.tolist(),
        "standard_deviation": stds.tolist(),
        "percentile_2_5": ci_low.tolist(),
        "percentile_97_5": ci_high.tolist(),
        "note": (
            "Residuals are spatially block-resampled within each frame; correlations "
            "larger than the chosen block size are not preserved. Perturbation sigmas "
            "must be set from independent experimental calibration."
        ),
    }
    (output_dir / "monte_carlo_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"\nSuccessful Monte Carlo fits: {valid.sum()}/{n_mc}")
    print("Monte Carlo 1-sigma parameter uncertainties:")
    for name, sigma in zip(parameter_names, stds):
        print(f"  {name:35s}: {sigma:.7g}")
    print(f"Monte Carlo results saved in: {output_dir.resolve()}")
    return summary


# ======================== CRLB CALCULATION ========================

# PTC calibration
PTC_CONVERSION_GAIN_E_PER_ADU = 6.824
PTC_READ_VARIANCE_ADU2 = 8.251

# Finite-difference steps in the units of each parameter
CRLB_STEPS = {
    "camera_distance_first_frame_mm": 1e-4,
    "pupil_diameter_mm": 1e-4,
    "spherical_Z40": 1e-4,
    "coma_x": 1e-4,
    "coma_y": 1e-4,
    "astigmatism_0_90": 1e-4,
    "astigmatism_45": 1e-4,
    "trefoil_x": 1e-4,
    "trefoil_y": 1e-4,
    "gaussian_blur_sigma_px": 1e-3,
    "center_correction": 1e-3,
}


def get_fit_parameter_names():

    names = ["camera_distance_first_frame_mm"]

    if FIT_PUPIL_DIAMETER:
        names.append("pupil_diameter_mm")

    names.extend(FIT_COEFFICIENTS)

    if FIT_GAUSSIAN_BLUR:
        names.append("gaussian_blur_sigma_px")

    if FIT_FRAME_CENTER_CORRECTIONS and ESTIMATE_AND_ACCOUNT_FOR_FRAME_CENTERS:
        for i in range(len(FRAME_OFFSETS_MM)):
            names.append(f"center_dx_{i:02d}")
            names.append(f"center_dy_{i:02d}")

    return names



ZERNIKE_PARAMETER_NAMES = [
    "tilt_x",
    "tilt_y",
    "defocus_Z20",
    "astigmatism_0_90",
    "astigmatism_45",
    "coma_x",
    "coma_y",
    "trefoil_x",
    "trefoil_y",
    "spherical_Z40",
    "secondary_astig_0_90",
    "secondary_astig_45",
    "quadrafoil_x",
    "quadrafoil_y",
    "secondary_spherical_Z60",
]


def is_zernike_parameter(name):
    return name in ZERNIKE_PARAMETER_NAMES

def is_lens_camera_distance(name):
    """Recognise common lens-camera distance parameter names."""
    name = name.lower().strip().replace("-", "_")

    return (
        ("camera" in name and "distance" in name)
        or "lens_camera" in name
        or name in (
            "z_camera",
            "z_cam",
            "z_camera_mm",
            "z_cam_mm",
            "camera_z",
            "camera_z_mm",
        )
    )


def select_parameters(parameter_names, selected_names=None):
    """
    Select Zernike coefficients and lens-camera distance.

    If selected_names is provided, use those exact parameter names.
    Otherwise, use automatic name recognition.
    """
    names = list(parameter_names)

    if selected_names is not None:
        missing = [n for n in selected_names if n not in names]
        if missing:
            raise ValueError(f"Parameters not found: {missing}")
        return [names.index(n) for n in selected_names], list(selected_names)

    indices = []
    selected = []

    for i, name in enumerate(names):
        if is_zernike_parameter(name) or is_lens_camera_distance(name):
            indices.append(i)
            selected.append(name)

    if not indices:
        raise ValueError(
            "No Zernike coefficients or lens-camera distance found. "
            "Check parameter_names or specify selected_names explicitly."
        )

    if not any(is_lens_camera_distance(n) for n in selected):
        raise ValueError(
            "Lens-camera distance was not recognised. "
            "Add its exact name to the distance-name rules or use selected_names."
        )

    return indices, selected


def plot_fit_and_crlb_correlations(
        fit_correlation,
        crlb_correlation,
        fit_parameter_names,
        crlb_parameter_names=None,
        selected_names=None,
        save_path="fit_and_crlb_zernike_correlations.png"):

    """
    Plot fit and CRLB correlation matrices for Zernike coefficients
    and lens-camera distance.

    The fit and CRLB matrices can have different dimensions or parameter
    orders, for example if the CRLB matrix includes a nuisance gain parameter.
    """

    fit_corr = np.asarray(fit_correlation, dtype=float)
    crlb_corr = np.asarray(crlb_correlation, dtype=float)

    fit_names = list(fit_parameter_names)
    crlb_names = (
        list(crlb_parameter_names)
        if crlb_parameter_names is not None
        else fit_names
    )

    # Validate matrix dimensions
    if fit_corr.shape != (len(fit_names), len(fit_names)):
        raise ValueError("Fit correlation matrix and parameter names do not match.")

    if crlb_corr.shape != (len(crlb_names), len(crlb_names)):
        raise ValueError("CRLB correlation matrix and parameter names do not match.")

    # Select the parameters from the fit matrix
    fit_indices, selected = select_parameters(
        fit_names, selected_names
    )

    # Find the same parameters in the CRLB matrix
    missing = [n for n in selected if n not in crlb_names]
    if missing:
        raise ValueError(
            f"Parameters missing from CRLB matrix: {missing}"
        )

    crlb_indices = [crlb_names.index(n) for n in selected]

    # Extract selected submatrices
    fit_selected = fit_corr[np.ix_(fit_indices, fit_indices)]
    crlb_selected = crlb_corr[np.ix_(crlb_indices, crlb_indices)]

    # Plot
    n = len(selected)
    figsize = max(7, 0.65 * n)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(2 * figsize, figsize),
        constrained_layout=True
    )

    matrices = [fit_selected, crlb_selected]
    titles = [
        "Fitted parameter correlations",
        "CRLB parameter correlations"
    ]

    images = []

    for ax, matrix, title in zip(axes, matrices, titles):

        image = ax.imshow(
            np.ma.masked_invalid(matrix),
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            interpolation="nearest"
        )

        images.append(image)

        ax.set_title(title, fontsize=13)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(selected, rotation=60, ha="right")
        ax.set_yticklabels(selected)

        ax.set_xlabel("Fitted parameter")
        ax.set_ylabel("Fitted parameter")

        # Show numerical values in the cells
        if n <= 20:
            for i in range(n):
                for j in range(n):
                    value = matrix[i, j]

                    if np.isfinite(value):
                        ax.text(
                            j, i, f"{value:.2f}",
                            ha="center",
                            va="center",
                            fontsize=8
                        )

    # Shared colour bar
    fig.colorbar(
        images[0],
        ax=axes,
        label="Correlation coefficient",
        shrink=0.8
    )

    fig.suptitle(
        "Zernike coefficients and lens-camera distance",
        fontsize=15
    )

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

    print("\nParameters included in the correlation matrices:")
    for name in selected:
        print("  ", name)

    return fit_selected, crlb_selected, selected

def plot_zernike_correlation(
        correlation_matrix,
        parameter_names,
        title="Zernike coefficient correlations",
        save_path="zernike_correlation_matrix.png"):

    corr = np.asarray(correlation_matrix)
    names = list(parameter_names)

    if corr.shape != (len(names), len(names)):
        raise ValueError("Correlation matrix dimensions do not match parameter names.")

    # Select only Zernike coefficients.
    # Adapt this condition if your script uses a different naming convention.
    indices = [
        i for i, name in enumerate(names)
        if "zernike" in name.lower()
        or name.lower().startswith("z")
        or "w040" in name.lower()
        or "w131" in name.lower()
    ]

    if not indices:
        raise ValueError(
            "No Zernike coefficients found. Check parameter_names."
        )

    zernike_corr = corr[np.ix_(indices, indices)]
    zernike_names = [names[i] for i in indices]

    n = len(indices)
    fig, ax = plt.subplots(
        figsize=(max(6, 0.65 * n), max(5, 0.65 * n))
    )

    sns.heatmap(
        zernike_corr,
        ax=ax,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 9},
        xticklabels=zernike_names,
        yticklabels=zernike_names,
        cbar_kws={"label": "Correlation coefficient"}
    )

    ax.set_title(title)
    ax.set_xlabel("Zernike coefficient")
    ax.set_ylabel("Zernike coefficient")

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

    print("Selected Zernike coefficients:")
    for name in zernike_names:
        print("  ", name)

    return zernike_corr, zernike_names


def calculate_model_derivatives(
    best_params,
    parameter_names,
    centers,
    lower_bounds,
    upper_bounds,
):
    """
    Numerical derivatives of the complete simulated stack with respect
    to every fitted parameter.

    The derivative stack has shape:
        (n_parameters, n_frames, height, width)
    """

    best_model, _ = simulate_stack(best_params, centers)

    derivatives = []

    for i, name in enumerate(parameter_names):

        if name.startswith("center_"):
            base_step = CRLB_STEPS["center_correction"]
        else:
            base_step = CRLB_STEPS.get(name, 1e-4)

        h = base_step

        can_plus = best_params[i] + h <= upper_bounds[i]
        can_minus = best_params[i] - h >= lower_bounds[i]

        if can_plus and can_minus:

            p_plus = best_params.copy()
            p_minus = best_params.copy()

            p_plus[i] += h
            p_minus[i] -= h

            model_plus, _ = simulate_stack(p_plus, centers)
            model_minus, _ = simulate_stack(p_minus, centers)

            derivative = (model_plus - model_minus) / (2.0 * h)

        elif can_plus:

            p_plus = best_params.copy()
            p_plus[i] += h

            model_plus, _ = simulate_stack(p_plus, centers)

            derivative = (model_plus - best_model) / h

        elif can_minus:

            p_minus = best_params.copy()
            p_minus[i] -= h

            model_minus, _ = simulate_stack(p_minus, centers)

            derivative = (best_model - model_minus) / h

        else:
            raise ValueError(
                f"Parameter {name} is at both bounds; "
                "cannot calculate its derivative."
            )

        derivatives.append(derivative)

        print(f"CRLB derivative: {name}")

    return best_model, np.asarray(derivatives)



def calculate_fisher_crlb(
    model,
    model_derivatives,
    gain,
    data_scale,
):
    """
    Fisher information for a Gaussian approximation to Poisson + read noise.

    The common intensity gain is included as a nuisance parameter.
    Its influence is retained when calculating the marginal covariance
    of the optical parameters.
    """

    mu = gain * model

    # Derivatives of expected mean.
    dmu = gain * model_derivatives

    # Add common gain as a nuisance parameter.
    dmu = np.concatenate(
        [dmu, model[None, ...]],
        axis=0
    )

    variance = (
        np.maximum(mu, 0.0)
        / (PTC_CONVERSION_GAIN_E_PER_ADU * data_scale)
        + PTC_READ_VARIANCE_ADU2 / data_scale**2
    )

    variance = np.maximum(variance, 1e-15)

    dvariance = (
        dmu /
        (PTC_CONVERSION_GAIN_E_PER_ADU * data_scale)
    )

    n_parameters = dmu.shape[0]

    fisher = np.zeros(
        (n_parameters, n_parameters),
        dtype=np.float64
    )

    for i in range(n_parameters):
        for j in range(i, n_parameters):

            mean_information = np.sum(
                dmu[i] * dmu[j] / variance
            )

            variance_information = 0.5 * np.sum(
                dvariance[i] * dvariance[j]
                / variance**2
            )

            value = mean_information + variance_information

            fisher[i, j] = value
            fisher[j, i] = value

    fisher = 0.5 * (fisher + fisher.T)

    # Invert the FULL Fisher matrix, including common_gain.
    covariance_full = np.linalg.pinv(
        fisher,
        rcond=1e-12
    )

    # Marginal covariance of the fitted parameters.
    # This is NOT the inverse of the optical-only Fisher block.
    n_optical = model_derivatives.shape[0]

    covariance_parameters = covariance_full[
        :n_optical,
        :n_optical
    ]

    crlb_full = np.sqrt(
        np.maximum(np.diag(covariance_full), 0.0)
    )

    crlb_parameters = crlb_full[:n_optical]

    denominator = np.outer(
        crlb_full,
        crlb_full
    )

    correlation_full = np.divide(
        covariance_full,
        denominator,
        out=np.zeros_like(covariance_full),
        where=denominator > 0
    )

    correlation_parameters = correlation_full[
        :n_optical,
        :n_optical
    ]

    return (
        fisher,
        covariance_full,
        crlb_full,
        correlation_full,
        covariance_parameters,
        crlb_parameters,
        correlation_parameters,
    )

def run_crlb_analysis(
    result,
    centers,
    data,
    data_scale,
    lower_bounds,
    upper_bounds,
    output_dir,
):

    parameter_names = get_fit_parameter_names()
    all_names = parameter_names + ["common_gain"]

    print("\n========== CRLB ANALYSIS ==========")

    model, derivatives = calculate_model_derivatives(
        best_params=result.x,
        parameter_names=parameter_names,
        centers=centers,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )

    gain, _ = fit_common_gain_and_residual(model, data)

    (
        fisher,
        covariance_full,
        crlb_full,
        correlation_full,
        covariance_parameters,
        crlb_parameters,
        correlation_parameters,
    ) = calculate_fisher_crlb(
        model=model,
        model_derivatives=derivatives,
        gain=gain,
        data_scale=data_scale,
    )

    print(f"\nCommon intensity gain: {gain:.8g}")

    print("\nCRLB standard deviations:")

    for name, uncertainty in zip(all_names, crlb_full):
        print(f"{name:35s}: {uncertainty:.8g}")

    print("\nFisher matrix condition number:")
    print(np.linalg.cond(fisher))

    output_dir.mkdir(parents=True, exist_ok=True)

    # Full matrices, including the nuisance gain.
    np.save(output_dir / "crlb_fisher_matrix_full.npy", fisher)
    np.save(output_dir / "crlb_covariance_matrix_full.npy", covariance_full)
    np.save(output_dir / "crlb_correlation_matrix_full.npy", correlation_full)

    # Parameter-only matrices (31 x 31 in the current configuration).
    np.save(
        output_dir / "crlb_covariance_matrix.npy",
        covariance_parameters
    )
    np.save(
        output_dir / "crlb_correlation_matrix.npy",
        correlation_parameters
    )
    np.save(
        output_dir / "crlb_standard_deviations.npy",
        crlb_parameters
    )

    with (output_dir / "crlb_results.csv").open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "parameter",
            "CRLB_standard_deviation",
            "units"
        ])

        for name, uncertainty in zip(all_names, crlb_full):

            if name in FIT_COEFFICIENTS:
                units = "RMS waves"
            elif name == "camera_distance_first_frame_mm":
                units = "mm"
            elif name.startswith("center_"):
                units = "pixels"
            elif name == "gaussian_blur_sigma_px":
                units = "pixels"
            elif name == "pupil_diameter_mm":
                units = "mm"
            else:
                units = "gain units"

            writer.writerow([name, uncertainty, units])

    print(f"\nCRLB results saved in: {output_dir.resolve()}")

    return (
        fisher,
        covariance_full,
        crlb_full,
        correlation_full,
        covariance_parameters,
        crlb_parameters,
        correlation_parameters,
    )

def check_covariance_diagonal(matrix, name):
    diagonal = np.diag(matrix)

    scale = max(np.max(np.abs(diagonal)), 1e-30)
    tolerance = 1e-5 * scale

    if np.any(diagonal < -tolerance):
        raise ValueError(
            f"{name}: significantly negative variance detected. "
            f"Minimum = {np.min(diagonal):.6e}, "
            f"tolerance = {tolerance:.6e}"
        )

    # Correct only tiny negative round-off errors
    diagonal = np.maximum(diagonal, 0.0)

    return diagonal

def save_fit_report(
    fitted_parameters,
    parameter_names,
    covariance,
    output_dir="fit_report",
    wavelength_nm=540.0,
    crlb_covariance=None,
):
    """
    Save fitted parameters, uncertainties and CRLB results.

    Parameters
    ----------
    fitted_parameters : array
        Optimized parameter vector, e.g. result.x.

    parameter_names : list
        Parameter names in exactly the same order as fitted_parameters.

    covariance : 2D array
        Covariance matrix from the fitting procedure.

    output_dir : str
        Directory for output files.

    wavelength_nm : float
        Wavelength used for Zernike coefficients in waves RMS.

    crlb_covariance : 2D array or None
        Optional separate CRLB covariance matrix.
        If None, covariance is assumed to be the CRLB covariance.
    """

    os.makedirs(output_dir, exist_ok=True)

    fitted_parameters = np.asarray(fitted_parameters)
    covariance = np.asarray(covariance)

    n = len(fitted_parameters)

    # Check dimensions
    if len(parameter_names) != n:
        raise ValueError("Number of parameter names does not match fitted parameters.")

    if covariance.shape != (n, n):
        raise ValueError("Covariance matrix has incorrect dimensions.")

    if crlb_covariance is None:
        crlb_covariance = covariance
        same_covariance = True
    else:
        crlb_covariance = np.asarray(crlb_covariance)
        if crlb_covariance.shape != (n, n):
            print("\n--- Covariance dimension diagnostic ---")
            print("Number of parameter names:", len(parameter_names))
            print("Parameter names:", parameter_names)
            
            print("Fitted parameter vector shape:",
                  np.asarray(fitted_parameters).shape)
            
            print("Fit covariance shape:",
                  np.asarray(covariance).shape)
            
            print("CRLB covariance shape:",
                  np.asarray(crlb_covariance).shape)
            print("---------------------------------------\n")
            raise ValueError("CRLB covariance matrix has incorrect dimensions.")
        same_covariance = False

    # Symmetrize matrices to suppress tiny numerical asymmetries
    covariance = (covariance + covariance.T) / 2
    crlb_covariance = (crlb_covariance + crlb_covariance.T) / 2

    # Calculate standard uncertainties
    # cov_diag = np.diag(covariance)
    # crlb_diag = np.diag(crlb_covariance)
    cov_diag = check_covariance_diagonal(covariance, "Fit covariance")
    crlb_diag = check_covariance_diagonal(crlb_covariance, "CRLB covariance")
    
    print("\n========== COVARIANCE DIAGNOSTICS ==========")
    
    print(f"Covariance shape: {covariance.shape}")
    print(f"CRLB shape:       {crlb_covariance.shape}")
    
    print(f"\nCovariance minimum diagonal: {np.min(cov_diag):.6e}")
    print(f"CRLB minimum diagonal:       {np.min(crlb_diag):.6e}")
    
    print(f"\nCovariance symmetry error: "
          f"{np.max(np.abs(covariance - covariance.T)):.6e}")
    
    print(f"CRLB symmetry error: "
          f"{np.max(np.abs(crlb_covariance - crlb_covariance.T)):.6e}")
    
    # Find parameters with negative variances
    for label, diagonal in [
        ("FIT COVARIANCE", cov_diag),
        ("CRLB COVARIANCE", crlb_diag)
    ]:
        print(f"\n{label}:")
        for i in np.where(diagonal < 0)[0]:
            name = parameter_names[i] if i < len(parameter_names) else f"parameter_{i}"
            print(f"  {i}: {name:35s} variance = {diagonal[i]:.6e}")
    
    # Eigenvalue diagnostics
    for label, matrix in [
        ("FIT COVARIANCE", covariance),
        ("CRLB COVARIANCE", crlb_covariance)
    ]:
        symmetric_matrix = 0.5 * (matrix + matrix.T)
        eigenvalues = np.linalg.eigvalsh(symmetric_matrix)
    
        print(f"\n{label} eigenvalues:")
        print(f"  Minimum: {np.min(eigenvalues):.6e}")
        print(f"  Maximum: {np.max(eigenvalues):.6e}")


    if np.any(cov_diag < 0) or np.any(crlb_diag < 0):
        raise ValueError(
            "Negative covariance diagonal detected. "
            "Check the covariance/Fisher matrix."
        )

    uncertainty = np.sqrt(cov_diag)
    crlb_uncertainty = np.sqrt(crlb_diag)

    # Correlation matrix from covariance
    denominator = np.outer(uncertainty, uncertainty)

    correlation = np.divide(
        covariance,
        denominator,
        out=np.full_like(covariance, np.nan, dtype=float),
        where=denominator > 0
    )

    # Force diagonal to 1 for parameters with nonzero variance
    for i in range(n):
        if uncertainty[i] > 0:
            correlation[i, i] = 1.0

    # Save correlation matrix
    np.save(
        os.path.join(output_dir, "correlation_matrix.npy"),
        correlation
    )

    # Save CSV report
    csv_file = os.path.join(output_dir, "fit_results.csv")

    with open(csv_file, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "Parameter",
            "Fitted value",
            "Covariance uncertainty",
            "CRLB uncertainty",
            "95% CI lower",
            "95% CI upper",
            "Fitted value (nm OPD, if Zernike)",
            "Uncertainty (nm OPD, if Zernike)"
        ])

        for i, name in enumerate(parameter_names):

            value = fitted_parameters[i]
            sigma = uncertainty[i]
            sigma_crlb = crlb_uncertainty[i]

            ci_low = value - 1.96 * sigma
            ci_high = value + 1.96 * sigma

            # Convert Zernike coefficients from waves to nm OPD
            # if "Z" in name or "coma" in name.lower():
            if name in FIT_COEFFICIENTS:
                value_nm = value * wavelength_nm
                sigma_nm = sigma * wavelength_nm
            else:
                value_nm = ""
                sigma_nm = ""

            writer.writerow([
                name,
                value,
                sigma,
                sigma_crlb,
                ci_low,
                ci_high,
                value_nm,
                sigma_nm
            ])

    # Save readable TXT report
    txt_file = os.path.join(output_dir, "fit_results.txt")

    with open(txt_file, "w") as f:

        f.write("OPTICAL PSF FITTING RESULTS\n")
        f.write("=" * 75 + "\n\n")

        f.write(f"Wavelength: {wavelength_nm} nm\n")
        f.write(f"Number of fitted parameters: {n}\n")
        f.write(
            "CRLB covariance: "
            + ("Same as covariance matrix\n" if same_covariance
               else "Separate matrix supplied\n")
        )

        f.write("\n")
        f.write(
            f"{'Parameter':30s} {'Value':>13s} "
            f"{'Cov. sigma':>13s} {'CRLB sigma':>13s}\n"
        )
        f.write("-" * 75 + "\n")

        for i, name in enumerate(parameter_names):

            f.write(
                f"{name:30s} "
                f"{fitted_parameters[i]:13.6g} "
                f"{uncertainty[i]:13.4g} "
                f"{crlb_uncertainty[i]:13.4g}\n"
            )

            if "Z" in name or "coma" in name.lower():
                f.write(
                    f"{'':30s} "
                    f"{'':13s} "
                    f"({uncertainty[i] * wavelength_nm:.4g} nm OPD)\n"
                )

        f.write("\n")
        f.write("CORRELATION MATRIX\n")
        f.write("-" * 75 + "\n")

        for i, name in enumerate(parameter_names):
            f.write(f"{name:30s} ")
            f.write(
                " ".join(
                    f"{v:8.3f}" for v in correlation[i]
                )
                + "\n"
            )

    print("\nFit report saved:")
    print(csv_file)
    print(txt_file)

    return {
        "uncertainty": uncertainty,
        "crlb_uncertainty": crlb_uncertainty,
        "correlation": correlation,
    }




def load_fixed_alignment_from_json(json_path: Path, expected_nframes: int) -> tuple[np.ndarray, dict]:
    """Load final (x,y) model centers from a previous post-fit-aligned result.

    In the producing script, postfit_alignment_corrections_xy_px=[dx,dy]
    are applied to the SIMULATED frame using scipy.ndimage.shift(shift=(dy,dx)).
    The saved frame_centers_xy_px already includes these translations as well as
    the earlier fitted center corrections.  Using that final array as the fixed
    centers reproduces the previous alignment without shifting the measured data
    and without applying the correction twice.
    """
    json_path = Path(json_path)
    if not json_path.is_file():
        raise FileNotFoundError(
            f"Alignment JSON not found: {json_path}. Put fit_results.json beside "
            "this script or update ALIGNMENT_JSON_FILE."
        )
    with json_path.open("r", encoding="utf-8") as f:
        saved = json.load(f)

    if not saved.get("postfit_frame_alignment_enabled", False):
        raise ValueError(
            "The selected JSON says postfit_frame_alignment_enabled is false; "
            "it does not contain the requested post-fit alignment."
        )

    centers = np.asarray(saved.get("frame_centers_xy_px"), dtype=float)
    shifts = np.asarray(saved.get("postfit_alignment_corrections_xy_px"), dtype=float)
    if centers.shape != (expected_nframes, 2):
        raise ValueError(
            f"JSON frame_centers_xy_px has shape {centers.shape}; "
            f"expected ({expected_nframes}, 2)."
        )
    if shifts.shape != (expected_nframes, 2):
        raise ValueError(
            f"JSON postfit_alignment_corrections_xy_px has shape {shifts.shape}; "
            f"expected ({expected_nframes}, 2)."
        )
    if not np.isfinite(centers).all() or not np.isfinite(shifts).all():
        raise ValueError("Alignment JSON contains non-finite center/shift values.")

    return centers, saved


def seed_parameters_from_previous_json(x0, parameter_names, saved):
    """Use previous best-fit distance, Zernike coefficients and blur as starts."""
    x0 = np.asarray(x0, dtype=float).copy()
    seed_map = {}
    if "camera_distance_first_frame_mm" in saved:
        seed_map["camera_distance_first_frame_mm"] = saved["camera_distance_first_frame_mm"]
    seed_map.update(saved.get("coefficients_rms_waves", {}))
    if "gaussian_blur_sigma_px" in saved:
        seed_map["gaussian_blur_sigma_px"] = saved["gaussian_blur_sigma_px"]

    for i, name in enumerate(parameter_names):
        if name in seed_map and np.isfinite(float(seed_map[name])):
            x0[i] = float(seed_map[name])
    return x0


def main():
    # Create the output directory before any intermediate or final files are saved.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not FIT_COEFFICIENTS:
        raise ValueError("Choose at least one Zernike coefficient in FIT_COEFFICIENTS.")
    path = locate_input()
    print(f"Input stack: {path}")
    measured_raw = load_stack(path)
    if measured_raw.shape[0] != len(FRAME_OFFSETS_MM):
        raise ValueError("Frame count does not match FRAME_OFFSETS_MM.")
    data, removed_backgrounds, data_scale = normalize_measured_stack(measured_raw)
    previous_alignment_result = None
    postfit_alignment_enabled = bool(POSTFIT_FRAME_ALIGNMENT)

    if USE_FIXED_POSTFIT_ALIGNMENT_FROM_JSON and Path(ALIGNMENT_JSON_FILE).is_file():
        centres, previous_alignment_result = load_fixed_alignment_from_json(
            ALIGNMENT_JSON_FILE, expected_nframes=measured_raw.shape[0]
        )
        print(f"Loaded fixed final frame centers from: {ALIGNMENT_JSON_FILE}")
        print("These centers already include the saved post-fit model translations; "
              "no additional image shift will be applied.")
    else:
        centres = estimate_all_centers_by_registration(measured_raw)
        if USE_FIXED_POSTFIT_ALIGNMENT_FROM_JSON:
            print(
                f"Alignment JSON not found: {ALIGNMENT_JSON_FILE}\n"
                "Continuing with freshly estimated frame centers and a new fit."
            )
            # With no saved alignment to reuse, align each simulated frame
            # to its measured counterpart after the optical fit.
            postfit_alignment_enabled = True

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
    if previous_alignment_result is not None:
        seed_names = ["camera_distance_first_frame_mm"]
        if FIT_PUPIL_DIAMETER:
            seed_names.append("pupil_diameter_mm")
        seed_names.extend(FIT_COEFFICIENTS)
        if FIT_GAUSSIAN_BLUR:
            seed_names.append("gaussian_blur_sigma_px")
        x0 = seed_parameters_from_previous_json(
            x0, seed_names, previous_alignment_result
        )
        # Keep seeds strictly inside the configured bounds.
        x0 = np.minimum(np.maximum(x0, np.asarray(lower) + 1e-10),
                        np.asarray(upper) - 1e-10)
        print("Initialized distance, Zernike coefficients and blur from previous JSON.")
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
        if USE_SPATIAL_WEIGHTING:
            spatial_weights = calculate_spatial_weights(data, centres)
            image_residual = (np.sqrt(spatial_weights) * residual).ravel()
        else:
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
    J = result.jac

    # Diagnostic covariance approximation only. For LOSS != "linear", SciPy's
    # result.jac is modified for the robust objective, so this is NOT a
    # conventional statistically calibrated covariance matrix. The Monte Carlo
    # refits below are the recommended uncertainty estimate for soft_l1.
    if LOSS != "linear":
        print(
            f"WARNING: LOSS={LOSS!r}; the Jacobian covariance below is only a "
            "local robust-curvature diagnostic, not a reliable parameter-error estimate. "
            "Use monte_carlo_uncertainties.csv for the perturbation/bootstrap estimate."
        )

    # Residual variance estimate
    residual_variance = (
        2 * result.cost / (len(result.fun) - len(result.x))
    )
    
    # Approximate parameter covariance
    fit_covariance = (
        np.linalg.pinv(J.T @ J) * residual_variance
    )
    
    np.save(
        os.path.join(OUTPUT_DIR, "fit_covariance.npy"),
        fit_covariance
    )

    #%%
    best_model, best_full = simulate_stack(result.x, centres)

    # Monte Carlo uncertainty analysis is performed before optional post-fit
    # image translations, so it quantifies the optical fit parameters themselves.
    mc_summary = run_monte_carlo_uncertainty(
        best_params=result.x,
        best_model=best_model,
        data=data,
        centers=centres,
        lower_bounds=lower,
        upper_bounds=upper,
        x_scale=x_scale,
        output_dir=OUTPUT_DIR,
    )

    centres_fitted = np.asarray(best_full.get("frame_centers_xy_px", centres), dtype=float)

    # Final translation-only registration, with optical coefficients held fixed.
    # Each frame is aligned directly against its measured image using the full
    # intensity residual. Positive dx/dy moves the simulated model right/up.
    postfit_alignment_corrections = np.zeros((len(FRAME_OFFSETS_MM), 2), dtype=float)
    if postfit_alignment_enabled:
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
                # max_nfev=80, x_scale=np.array([0.25, 0.25]),
                max_nfev=80, x_scale=np.array([1.5, 1.5]),
            )
            dx, dy = map(float, align_result.x)
            postfit_alignment_corrections[frame_i] = [dx, dy]
            aligned_model[frame_i] = ndi_shift(
                base, shift=(dy, dx), order=3, mode="constant", cval=0.0,
                prefilter=True
            )
            centres_fitted[frame_i] += [dx, dy]
        best_model = aligned_model
    print(postfit_alignment_corrections)
#%%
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
        "postfit_frame_alignment_enabled": bool(postfit_alignment_enabled),
        "postfit_alignment_bound_px": float(POSTFIT_ALIGNMENT_BOUND_PX),
        "fixed_alignment_loaded_from_json": (
            str(ALIGNMENT_JSON_FILE) if previous_alignment_result is not None else None
        ),
        "fixed_alignment_centers_xy_px": (
            centres.tolist() if previous_alignment_result is not None else None
        ),
        "removed_border_medians_original_units": removed_backgrounds.tolist(),
        "pupil_samples": int(N_PUPIL_FIT),
        "function_evaluations": int(result.nfev),
        "elapsed_seconds": float(elapsed),
        "monte_carlo_enabled": bool(RUN_MONTE_CARLO),
        "monte_carlo_successful_realizations": (
            int(mc_summary["successful_realizations"]) if mc_summary is not None else 0
        ),
        "monte_carlo_uncertainty_file": (
            "monte_carlo_uncertainties.csv" if mc_summary is not None else None
        ),
        "jacobian_covariance_note": (
            "For robust loss functions this is a local curvature diagnostic, not a "
            "conventional calibrated covariance estimate."
            if LOSS != "linear" else "Conventional linear-loss covariance approximation."
        ),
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

    def plot_comparison(data,fitted,residual):
        # Comparison montage: rows = measured, fitted, residual; columns = z frames.
        fig, axes = plt.subplots(3, len(FRAME_OFFSETS_MM), figsize=(2.0 * len(FRAME_OFFSETS_MM), 6.4), squeeze=False)
        vmax = float(np.percentile(np.maximum(data, 0), 99.8))
        vmax = max(vmax, 1e-6)
        # res_lim = max(float(np.percentile(np.abs(residual), 99.5)), 1e-5)
        res_lim = .2#max(float(np.percentile(np.abs(residual), 99.5)), 1e-5)
        print('RES LIM:')
        print(res_lim)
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
        # Use explicit binary file handles for Windows-safe Matplotlib output.
        montage_png = (OUTPUT_DIR / "measured_fit_residual_montage.png").resolve()
        with montage_png.open("wb") as output_file:
            fig.savefig(output_file, format="png", dpi=180, bbox_inches="tight")
        montage_pdf = (OUTPUT_DIR / "measured_fit_residual_montage.pdf").resolve()
        with montage_pdf.open("wb") as output_file:
            fig.savefig(output_file, format="pdf", bbox_inches="tight")
        # plt.close(fig)
    plot_comparison(data,fitted,residual)

    # Individual measured/model/residual frames, also useful for inspecting alignment.
    # for i, zoff in enumerate(FRAME_OFFSETS_MM):
    #     fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
    #     ax[0].imshow(data[i], origin="lower", cmap="inferno", vmin=0, vmax=vmax)
    #     ax[0].set_title(f"Measured {zoff:+.0f} mm")
    #     ax[1].imshow(fitted[i], origin="lower", cmap="inferno", vmin=0, vmax=vmax)
    #     ax[1].set_title("Fitted model")
    #     ax[2].imshow(residual[i], origin="lower", cmap="coolwarm", vmin=-res_lim, vmax=res_lim)
    #     ax[2].set_title("Residual")
    #     for a in ax:
    #         a.set_xticks([]); a.set_yticks([])
    #     fig.tight_layout()
    #     frame_png = (OUTPUT_DIR / f"frame_{i:02d}_offset_{zoff:+.0f}mm.png").resolve()
    #     with frame_png.open("wb") as output_file:
    #         fig.savefig(output_file, format="png", dpi=150, bbox_inches="tight")
    #     plt.close(fig)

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

    # # -------------------------------------------------------
    # # EXAMPLE: load results from your fitting procedure
    # # -------------------------------------------------------

    # if __name__ == "__main__":

    #     # Load saved results
    #     fitted_parameters = np.load("fit_parameters.npy")
    #     covariance = np.load("crlb_covariance.npy")

    #     # IMPORTANT:
    #     # Replace these names with the actual parameter names
    #     # from your fitting script, in the correct order.
    #     parameter_names = [
    #         "camera_distance_first_frame",
    #         "spherical_Z40",
    #         "coma_x",
    #         "coma_y",
    #         "gaussian_blur_sigma",
    #     ]

    #     save_fit_report(
    #         fitted_parameters=fitted_parameters,
    #         parameter_names=parameter_names,
    #         covariance=covariance,
    #         output_dir="fit_report",
    #         wavelength_nm=540.0,
    #     )


# ======================== CRLB ========================

    do_crlb = True
    
    if do_crlb:
    
        (
            fisher,
            covariance_full,
            crlb_full,
            correlation_full,
            covariance_crlb,
            crlb_parameters,
            correlation_crlb,
        ) = run_crlb_analysis(
            result=result,
            centers=centres,
            data=data,
            data_scale=data_scale,
            lower_bounds=lower,
            upper_bounds=upper,
            output_dir=OUTPUT_DIR,
        )
    
        # Save the fitted parameter vector and names.
        np.save(
            OUTPUT_DIR / "fit_parameters.npy",
            result.x
        )
    
        np.save(
            OUTPUT_DIR / "fit_covariance.npy",
            fit_covariance
        )
    
        np.save(
            OUTPUT_DIR / "fit_crlb_covariance.npy",
            covariance_crlb
        )
    
    
        fit_sigma = np.sqrt(np.maximum(np.diag(fit_covariance), 0.0)        )
        
        fit_correlation = np.divide(
            fit_covariance,
            np.outer(fit_sigma, fit_sigma),
            out=np.zeros_like(fit_covariance),
            where=np.outer(fit_sigma, fit_sigma) > 0
        )
        
        np.save(
            OUTPUT_DIR / "fit_correlation_matrix.npy",
            fit_correlation
        )
    
    
        with (OUTPUT_DIR / "fit_parameter_names.json").open(
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                get_fit_parameter_names(),
                f,
                indent=2
            )
    
        save_fit_report(
            fitted_parameters=result.x,
            parameter_names=get_fit_parameter_names(),
            covariance=fit_covariance,
            crlb_covariance=covariance_crlb,
            output_dir=OUTPUT_DIR,
            wavelength_nm=WAVELENGTH_NM,
        )

#%%
if __name__ == "__main__":
    

    main()
    
    script_path = os.path.abspath(__file__)
    # Create a unique evaluation folder
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    dataset_name = "PYTHON_SCRIPT" 

    output_folder = os.path.join(
    OUTPUT_DIR,
    "PYTHON_SCRIPT",
    f"{dataset_name}_{timestamp}"
    ) 

    os.makedirs(output_folder, exist_ok=True)

    # Save a copy of the script used
    shutil.copy2(
        script_path,
        os.path.join(output_folder, os.path.basename(script_path))
    )
    files_to_copy = [
        "fit_results.csv",
        "fit_results.json",
        "measured_fit_residual_montage.png",
    ]
    for f in files_to_copy:
        shutil.copy2(
        os.path.join(OUTPUT_DIR,f),
        os.path.join(output_folder, f))