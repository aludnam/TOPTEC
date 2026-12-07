#!/usr/bin/env python3
"""Zernike-only aberrated PSF with physical Fresnel defocus propagation.

Configuration defaults
----------------------
Wavelength              : 540 nm
Thin-lens focal length   : 100 mm
Object distance          : 600 mm
Paraxial image distance  : 120 mm (thin-lens approximation)
Effective pupil diameter : 22.86 mm (edit for your diaphragm)
Camera pixel pitch       : 5.5 um (IDS UI-3370CP Rev. 2)
Output image             : centered 256 x 256 camera-pixel crop
Defocus sweep            : -5 mm to +5 mm in 1 mm steps
Filename coordinate       : 100 mm + defocus, so names span z095p0mm to z105p0mm
Output folder              : nested under a folder named for spherical_Z40

Model
-----
The field immediately after the ideal focusing system is represented by
an ideal converging spherical wave whose paraxial focus is at s_image,
multiplied by a pupil mask and a phase-only Zernike wavefront. For each
requested camera position z = s_image + defocus, the code evaluates the
Fresnel integral using a single-FFT scaled formulation. The rapidly varying
ideal focusing phase and Fresnel input chirp are combined analytically
before sampling, reducing artificial pupil aliasing.

This is intentionally a Zernike-only, paraxial model. It does NOT ray-trace
the actual thick LA1509-A-ML lens or predict its aberration coefficients.
You specify Zernike coefficients yourself. The lens focal length and object
distance set the nominal image distance; set IMAGE_DISTANCE_MM manually if
you have calibrated the real best-focus plane.

Zernike coefficients are RMS waves at the given wavelength, using normalized
radial Zernike modes (each mode has unit RMS over a uniformly weighted unit
disk). The physical defocus sweep is represented by propagation distance;
the optional Z20 coefficient is an ADDITIONAL pupil defocus and is normally
left at zero to avoid double-counting defocus.

Dependencies
------------
pip install numpy scipy matplotlib tifffile
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
import tifffile
from scipy.ndimage import map_coordinates


# ========================= USER SETTINGS =========================

# Optical configuration
WAVELENGTH_NM = 540.0
FOCAL_LENGTH_MM = 100.0
OBJECT_DISTANCE_MM = 340.0

# If None, use the thin-lens image distance. If you have measured the
# real best-focus distance from the relevant exit-pupil/reference plane,
# enter it here instead (mm).
# IMAGE_DISTANCE_MM = 120.0
IMAGE_DISTANCE_MM = 140.0

# Effective illuminated pupil / centered diaphragm opening.
# Set to the actual aperture diameter (<= clear aperture) in your setup.
PUPIL_DIAMETER_MM = 22.86

# Computational pupil grid. The window must be larger than the pupil.
PUPIL_WINDOW_MM = 32.0
N_PUPIL = 2048

# Camera and output crop. 256 x 256 matches your measured TIFF crop.
CAMERA_PIXEL_UM = 5.5
OUTPUT_PIXELS = 256
PIXEL_INTEGRATION_SAMPLES = 3   # 3x3 quadrature samples per camera pixel

# Defocus is camera-plane displacement relative to IMAGE_DISTANCE_MM.
# These signed values are used for the actual propagation.
DEFOCUS_VALUES_MM = np.arange(-5.0, 5.0 + 0.001, .2)

# For output filenames only, label each plane as Z = 100 mm + defocus.
# The propagation still uses DEFOCUS_VALUES_MM unchanged. Thus -5..+5 mm
# are named z095p0mm..z105p0mm, avoiding negative numbers in filenames.
FILENAME_Z_OFFSET_MM = 100.0

# Optional diaphragm decenter relative to the nominal pupil center.
# This shifts the aperture mask, while Zernike coordinates remain centered
# on the nominal optical axis. Use (0, 0) for a centered diaphragm.
DIAPHRAGM_OFFSET_XY_MM = (0.0, 0.0)


# Output options
OUTPUT_DIR = Path("zernike_psf_output")
SAVE_UINT16_TIFF = True
SHOW_PLOTS = True


# ========================= ZERNIKE PUPIL PHASE =========================

def zernike_phase_waves(rho: np.ndarray,
                        theta: np.ndarray,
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

    # Each listed Zernike mode is normalized to unit RMS over the unit disk.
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


# ========================= PROPAGATION =========================

def scaled_fresnel_psf(defocus_mm: float,
                       wavelength_m: float,
                       image_distance_m: float,
                       pupil_diameter_m: float,
                       pupil_window_m: float,
                       n_pupil: int,
                       pixel_pitch_m: float,
                       output_pixels: int,
                       pixel_integration_samples: int,
                       diaphragm_offset_x_m: float,
                       diaphragm_offset_y_m: float,
                       zernike_coeffs: dict[str, float]):
    """Propagate a Zernike-phase pupil to a camera plane at image distance + defocus.

    Returns
    -------
    intensity_camera : float64 array, shape (output_pixels, output_pixels)
        Pixel-area-averaged intensity with arbitrary physical scale.
    intensity_high_res : float64 array, shape (n_pupil, n_pupil)
        Fine-grid intensity in the propagated plane before camera integration.
    dx_out : float
        High-resolution output-plane sample spacing [m].
    """
    if pupil_diameter_m <= 0 or pupil_diameter_m >= pupil_window_m:
        raise ValueError("PUPIL_DIAMETER_MM must be positive and smaller than PUPIL_WINDOW_MM.")
    if n_pupil < 256 or n_pupil % 2:
        raise ValueError("N_PUPIL should be an even integer >= 256.")

    z_m = image_distance_m + defocus_mm * 1e-3
    if z_m <= 0:
        raise ValueError("Camera propagation distance must remain positive.")

    dx_p = pupil_window_m / n_pupil
    coords = (np.arange(n_pupil) - n_pupil // 2) * dx_p
    Xp, Yp = np.meshgrid(coords, coords, indexing="xy")

    # The aperture is a circular opening centered at the specified diaphragm
    # offset. Aberration polynomials are evaluated in pupil coordinates whose
    # origin is the nominal optical axis and normalized by the pupil radius.
    xp_rel = Xp - diaphragm_offset_x_m
    yp_rel = Yp - diaphragm_offset_y_m
    rho_ap = np.sqrt(xp_rel**2 + yp_rel**2) / (pupil_diameter_m / 2.0)
    aperture = (rho_ap <= 1.0)

    # Evaluate Zernikes in coordinates normalized to the nominal pupil radius.
    # For a centered pupil these are the same coordinates as rho_ap/theta_ap.
    rho_z = np.sqrt(Xp**2 + Yp**2) / (pupil_diameter_m / 2.0)
    theta_z = np.arctan2(Yp, Xp)
    phase_waves = zernike_phase_waves(rho_z, theta_z, zernike_coeffs)

    # Enforce unit-disk pupil for phase interpretation; the pupil mask itself
    # determines where the field exists. For a decentered stop, the phase is
    # still referenced to the nominal optical axis as expected for lens errors.
    phase_waves = np.where(aperture, phase_waves, 0.0)

    k = 2.0 * np.pi / wavelength_m

    # The ideal exit-pupil field converges to image_distance_m, so its ideal
    # quadratic phase is -k*r^2/(2*image_distance). In the Fresnel integral to
    # z, the input chirp is +k*r^2/(2*z). Combine these phases analytically
    # before sampling: this avoids sampling two rapid, cancelling chirps.
    residual_defocus_phase = (
        0.5 * k * (1.0 / z_m - 1.0 / image_distance_m) * (Xp**2 + Yp**2)
    )

    pupil_field_for_fft = aperture.astype(np.complex128) * np.exp(
        1j * (2.0 * np.pi * phase_waves + residual_defocus_phase)
    )

    # Scaled single-FFT Fresnel propagation. The unneeded output quadratic
    # phase has unit modulus and can be omitted when only intensity is needed.
    spectrum = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(pupil_field_for_fft))
    )
    fx = np.fft.fftshift(np.fft.fftfreq(n_pupil, d=dx_p))
    x_out = wavelength_m * z_m * fx
    dx_out = float(x_out[1] - x_out[0])

    # Integral scale factor. Absolute intensity is still in arbitrary units
    # because the incident field amplitude is not calibrated.
    intensity_high_res = np.abs(spectrum * dx_p**2 / (wavelength_m * z_m))**2

    # Integrate intensity over each square camera pixel with a regular grid
    # of subpixel quadrature samples, using interpolation on the finer field.
    camera_pitch = pixel_pitch_m
    camera_centers = (np.arange(output_pixels) - (output_pixels - 1) / 2.0) * camera_pitch
    sub = max(1, int(pixel_integration_samples))
    sub_offsets = ((np.arange(sub) + 0.5) / sub - 0.5) * camera_pitch

    # Output fine-grid index origin is the optical axis at index n_pupil//2.
    center_index = n_pupil // 2
    intensity_camera = np.zeros((output_pixels, output_pixels), dtype=np.float64)

    for dy in sub_offsets:
        y_query_m = camera_centers + dy
        iy = center_index + y_query_m / dx_out
        for dx in sub_offsets:
            x_query_m = camera_centers + dx
            ix = center_index + x_query_m / dx_out
            IX, IY = np.meshgrid(ix, iy, indexing="xy")
            sampled = map_coordinates(
                intensity_high_res,
                [IY, IX],
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            )
            intensity_camera += sampled

    intensity_camera /= float(sub * sub)
    return intensity_camera, intensity_high_res, dx_out


def save_tiffs(out_dir: Path, filename_z_mm: float, raw: np.ndarray) -> tuple[Path, Path, Path]:
    """Save TIFFs using a positive filename coordinate (offset from signed defocus)."""
    if filename_z_mm <= 0:
        raise ValueError("Filename Z coordinate must be positive. Increase FILENAME_Z_OFFSET_MM.")
    tag = f"{filename_z_mm:05.1f}".replace('.', 'p')
    raw_path = out_dir / f"psf_z{tag}mm_raw_float32.tiff"
    norm_path = out_dir / f"psf_z{tag}mm_norm_float32.tiff"
    u16_path = out_dir / f"psf_z{tag}mm_norm_uint16.tiff"

    raw32 = np.asarray(raw, dtype=np.float32)
    peak = float(np.max(raw))
    norm = raw / peak if peak > 0 else raw.copy()
    norm32 = np.asarray(np.clip(norm, 0.0, 1.0), dtype=np.float32)
    u16 = np.rint(norm32 * 65535.0).astype(np.uint16)

    tifffile.imwrite(raw_path, raw32, photometric="minisblack")
    tifffile.imwrite(norm_path, norm32, photometric="minisblack")
    if SAVE_UINT16_TIFF:
        tifffile.imwrite(u16_path, u16, photometric="minisblack")
    return raw_path, norm_path, u16_path


def main(spherical_RMS = 0.0):
    # Zernike coefficients in RMS waves at WAVELENGTH_NM.
    # These two non-zero values are ILLUSTRATIVE ONLY, not measured/specification
    # values for the LA1509-A-ML. Set to 0.0 for a diffraction-limited baseline.
    ZERNIKE_RMS_WAVES = {
        "tilt_x": 0.00,
        "tilt_y": 0.00,
        "defocus_Z20": 0.00,          # extra wavefront defocus; usually leave 0
        "astigmatism_0_90": 0.00,     # Z2,+2 = sqrt(6)*rho^2*cos(2 theta)
        "astigmatism_45": 0.00,       # Z2,-2 = sqrt(6)*rho^2*sin(2 theta)
        "coma_x": 0.00,
        "coma_y": 0.00,
        "trefoil_x": 0.00,
        "trefoil_y": 0.00,
        "spherical_Z40": spherical_RMS,        # primary spherical aberration
        "secondary_astig_0_90": 0.00,
        "secondary_astig_45": 0.00,
        "quadrafoil_x": 0.00,
        "quadrafoil_y": 0.00,
        "secondary_spherical_Z60": 0.00,
    }

    wavelength_m = WAVELENGTH_NM * 1e-9
    f_m = FOCAL_LENGTH_MM * 1e-3
    object_m = OBJECT_DISTANCE_MM * 1e-3
    if IMAGE_DISTANCE_MM is None:
        image_distance_m = 1.0 / (1.0 / f_m - 1.0 / object_m)
        image_source = "thin-lens estimate"
    else:
        image_distance_m = IMAGE_DISTANCE_MM * 1e-3
        image_source = "user-specified/calibrated"

    pupil_diameter_m = PUPIL_DIAMETER_MM * 1e-3
    pupil_window_m = PUPIL_WINDOW_MM * 1e-3
    pixel_pitch_m = CAMERA_PIXEL_UM * 1e-6
    dx_pupil = pupil_window_m / N_PUPIL

    if PUPIL_WINDOW_MM <= PUPIL_DIAMETER_MM:
        raise ValueError("PUPIL_WINDOW_MM must be larger than PUPIL_DIAMETER_MM.")
    if OUTPUT_PIXELS * CAMERA_PIXEL_UM * 1e-3 > 0.9 * (N_PUPIL * wavelength_m * image_distance_m / (PUPIL_WINDOW_MM * 1e-3)):
        print("Warning: camera crop approaches/exceeds the computed Fourier-plane field of view. Reduce OUTPUT_PIXELS or PUPIL_WINDOW_MM, or increase N_PUPIL.")

    # Make a dedicated result folder for this primary spherical-aberration
    # coefficient. Example: zernike_psf_output/spherical_Z40_p0p200waves
    spherical_value = float(ZERNIKE_RMS_WAVES.get("spherical_Z40", 0.0))
    spherical_token = f"{spherical_value:+.3f}".replace("+", "p").replace("-", "m").replace(".", "p")
    output_dir = OUTPUT_DIR / f"fineZ-d140mm_spherical_Z40_{spherical_token}waves"
    output_dir.mkdir(parents=True, exist_ok=True)

    filename_z_values = FILENAME_Z_OFFSET_MM + np.asarray(DEFOCUS_VALUES_MM, dtype=float)
    if np.any(filename_z_values <= 0):
        raise ValueError("FILENAME_Z_OFFSET_MM + every defocus value must be positive.")

    print("\nZernike-only PSF defocus simulation")
    print("-----------------------------------")
    print(f"Wavelength                 : {WAVELENGTH_NM:.3f} nm")
    print(f"Focal length                : {FOCAL_LENGTH_MM:.3f} mm")
    print(f"Object distance             : {OBJECT_DISTANCE_MM:.3f} mm")
    print(f"Nominal image distance      : {image_distance_m*1e3:.4f} mm ({image_source})")
    print(f"Pupil diameter              : {PUPIL_DIAMETER_MM:.3f} mm")
    print(f"Pupil sampling              : {dx_pupil*1e6:.3f} um")
    print(f"Camera pixel pitch          : {CAMERA_PIXEL_UM:.3f} um")
    print(f"Output image                : {OUTPUT_PIXELS} x {OUTPUT_PIXELS}")
    print(f"Defocus offsets [mm]        : {list(np.asarray(DEFOCUS_VALUES_MM, dtype=float))}")
    print(f"Filename Z positions [mm]   : {list(filename_z_values)}")
    print(f"Spherical aberration Z40    : {spherical_value:+.4f} RMS waves")
    print(f"Output folder               : {output_dir.resolve()}")
    print("Zernike coefficients [RMS waves]:")
    for name, value in ZERNIKE_RMS_WAVES.items():
        if float(value) != 0.0:
            print(f"  {name:26s} {value:+.4f}")
    if not any(float(v) != 0.0 for v in ZERNIKE_RMS_WAVES.values()):
        print("  (all zero: ideal pupil; physical defocus is still propagated)")

    raw_images = []
    norm_images = []
    rows = []
    for dz in DEFOCUS_VALUES_MM:
        print(f"Simulating defocus {dz:+.1f} mm ...")
        image, high_res, dx_out = scaled_fresnel_psf(
            defocus_mm=float(dz),
            wavelength_m=wavelength_m,
            image_distance_m=image_distance_m,
            pupil_diameter_m=pupil_diameter_m,
            pupil_window_m=pupil_window_m,
            n_pupil=N_PUPIL,
            pixel_pitch_m=pixel_pitch_m,
            output_pixels=OUTPUT_PIXELS,
            pixel_integration_samples=PIXEL_INTEGRATION_SAMPLES,
            diaphragm_offset_x_m=DIAPHRAGM_OFFSET_XY_MM[0] * 1e-3,
            diaphragm_offset_y_m=DIAPHRAGM_OFFSET_XY_MM[1] * 1e-3,
            zernike_coeffs=ZERNIKE_RMS_WAVES,
        )
        raw_images.append(image)
        peak = float(image.max())
        normalized = image / peak if peak > 0 else image.copy()
        norm_images.append(normalized)
        filename_z_mm = FILENAME_Z_OFFSET_MM + float(dz)
        raw_path, norm_path, u16_path = save_tiffs(output_dir, filename_z_mm, image)
        # A simple compact summary (pixel peak is meaningful comparatively
        # only when the input amplitude, sampling and model are held fixed).
        rows.append({
            "defocus_offset_mm": float(dz),
            "filename_z_mm": filename_z_mm,
            "camera_plane_mm_from_reference": image_distance_m * 1e3 + float(dz),
            "spherical_Z40_rms_waves": spherical_value,
            "peak_arbitrary_units": peak,
            "pixel_pitch_um": CAMERA_PIXEL_UM,
            "output_pixels": OUTPUT_PIXELS,
            "output_tiff_raw": raw_path.name,
            "output_tiff_normalized": norm_path.name,
            "high_res_plane_sampling_um": dx_out * 1e6,
        })

    # Save arrays for subsequent numerical fitting/comparison.
    np.save(output_dir / "psf_sweep_raw.npy", np.asarray(raw_images, dtype=np.float32))
    np.save(output_dir / "psf_sweep_normalized.npy", np.asarray(norm_images, dtype=np.float32))
    # Store both the physical signed offsets and positive filename labels.
    np.save(output_dir / "defocus_offsets_mm.npy", np.asarray(DEFOCUS_VALUES_MM, dtype=np.float64))
    np.save(output_dir / "filename_z_values_mm.npy", np.asarray(filename_z_values, dtype=np.float64))

    with (output_dir / "psf_sweep_summary.csv").open("w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Montage: per-frame normalized display, columns represent defocus.
    nframes = len(DEFOCUS_VALUES_MM)
    ncols = min(6, nframes)
    nrows = int(np.ceil(nframes / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6*ncols, 2.8*nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (dz, image) in enumerate(zip(DEFOCUS_VALUES_MM, norm_images)):
        ax = axes.ravel()[i]
        ax.imshow(image, origin="lower", cmap="inferno", vmin=0, vmax=1)
        filename_z_mm = FILENAME_Z_OFFSET_MM + float(dz)
        ax.set_title(f"$z={filename_z_mm:.1f}$ mm\n$(\\Delta z={dz:+.1f}$ mm)", fontsize=9)
        ax.set_xlabel("camera pixels", fontsize=8)
        ax.set_ylabel("camera pixels", fontsize=8)
        ax.axis("on")
        ax.tick_params(labelsize=7)
    fig.suptitle("Zernike pupil PSFs — each image normalized to its own peak", y=1.01)
    fig.tight_layout()
    fig.savefig(output_dir / "psf_montage_linear.png", dpi=180, bbox_inches="tight")
    fig.savefig(output_dir / "psf_montage_linear.pdf", bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    # Log montage, normalized individually; useful for rings/halo.
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6*ncols, 2.8*nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (dz, image) in enumerate(zip(DEFOCUS_VALUES_MM, norm_images)):
        ax = axes.ravel()[i]
        ax.imshow(np.log10(np.maximum(image, 1e-6)), origin="lower", cmap="inferno", vmin=-6, vmax=0)
        filename_z_mm = FILENAME_Z_OFFSET_MM + float(dz)
        ax.set_title(f"$z={filename_z_mm:.1f}$ mm\n$(\\Delta z={dz:+.1f}$ mm)", fontsize=9)
        ax.set_xlabel("camera pixels", fontsize=8)
        ax.set_ylabel("camera pixels", fontsize=8)
        ax.axis("on")
        ax.tick_params(labelsize=7)
    fig.suptitle("Zernike pupil PSFs — log intensity", y=1.01)
    fig.tight_layout()
    fig.savefig(output_dir / "psf_montage_log.png", dpi=180, bbox_inches="tight")
    fig.savefig(output_dir / "psf_montage_log.pdf", bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    print(f"\nFinished. Results saved to: {output_dir.resolve()}")
    print("Main outputs:")
    print("  psf_z095p0mm_raw_float32.tiff ...    raw intensity, arbitrary units; positive Z labels")
    print("  psf_z095p0mm_norm_float32.tiff ...   each image normalized to peak")
    if SAVE_UINT16_TIFF:
        print("  psf_z095p0mm_norm_uint16.tiff ...    16-bit viewing copy")
    print("  psf_montage_linear.png / .pdf")
    print("  psf_montage_log.png / .pdf")
    print("  psf_sweep_raw.npy, psf_sweep_normalized.npy, psf_sweep_summary.csv")
    print("  defocus_offsets_mm.npy and filename_z_values_mm.npy")


if __name__ == "__main__":
    # for spherical_RMS in (0,.2,.4,.8, 1,1.2):
    for spherical_RMS in (1.5,2.):
        main(spherical_RMS = spherical_RMS)
