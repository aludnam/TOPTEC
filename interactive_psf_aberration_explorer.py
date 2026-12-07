#!/usr/bin/env python3
"""
Interactive manual PSF-stack explorer based on simulate_stack() in the supplied
psf_fit_refined_centering_gaussian_blur_alignment_monte_carlo(3).py script.

Put this file in the same folder as the original fitting script, edit the
settings below, and run:
    python interactive_psf_aberration_explorer.py

The sliders change:
  - spherical_Z40
  - astigmatism_0_90 and astigmatism_45 (two astigmatism orientations)
  - coma_x and coma_y (two coma orientations)
  - camera distance of the first frame

Coefficients are RMS-normalized Zernike waves at WAVELENGTH_NM, as in the
original model. One common intensity gain is recalculated at each slider update.
"""

from pathlib import Path
import importlib.util
import numpy as np
import tifffile
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.ndimage import shift as ndi_shift

# ---------------------------------------------------------------------------
# USER SETTINGS
# ---------------------------------------------------------------------------

# HERE = Path(__file__).resolve().parent
# ORIGINAL_SCRIPT = HERE / "psf_fit_refined_centering_gaussian_blur_alignment_monte_carlo(3).py"
# ORIGINAL_SCRIPT = Path(r"C:\Users\lab\Documents\Ondrej\python\psf_fit_refined_centering_gaussian_blur_alignment_monte_carlo.py")
# ORIGINAL_SCRIPT = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_AC254-150-B-ML_CurvedToSource-distCollim\PYTHON_SCRIPT\PYTHON_SCRIPT_2026-12-01_09-21-54\psf_fit_refined_centering_gaussian_blur_alignment_monte_carlo.py")
# ORIGINAL_SCRIPT = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_AC254-150-B-ML_CurvedToCam-distCollim\PYTHON_SCRIPT\PYTHON_SCRIPT_2026-12-03_08-18-50\psf_fit_refined_centering_gaussian_blur_alignment_monte_carlo.py")
# ORIGINAL_SCRIPT = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_LBF254-150-B_CurvedToSource-distCollim\PYTHON_SCRIPT\PYTHON_SCRIPT_2026-12-03_08-40-56\psf_fit_refined_centering_gaussian_blur_alignment_monte_carlo.py")
# ORIGINAL_SCRIPT = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_LA1509-A-ML_CurvedToSource-distCollimated\PYTHON_SCRIPT\PYTHON_SCRIPT_2026-12-03_11-22-19\psf_fit_refined_centering_gaussian_blur_alignment_monte_carlo.py")
ORIGINAL_SCRIPT = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_AC254-150-B-ML_CurvedToSource-dist335mm\PYTHON_SCRIPT\PYTHON_SCRIPT_2026-12-07_09-39-27\psf_fit_refined_centering_gaussian_blur_alignment_monte_carlo.py")
SELECTED_FRAMES = range(9)#[1:8]  
# Set this to a full path if you do not want to use IMAGE_FILE / IMAGE_NAME
# configured in the original script.
MEASURED_TIFF = None  # e.g. Path(r"D:\data\my_stack_128x128.tiff")

# The original script assumes 1 mm between successive frames.
FRAME_STEP_MM = 1.0

# Use all frames in the TIFF. Set e.g. 8 to use only the first 8 frames.
N_FRAMES = None

# Slider ranges. Aberration coefficients are in RMS waves.
ABERRATION_LIMIT_WAVES = 2.0
CAMERA_DISTANCE_RANGE_MM = 5.0  # +/- around the original script's start value

# If the original fitting run's fit_results.json exists, reuse its final
# per-frame centers (including its post-fit translations).
REUSE_SAVED_ALIGNMENT = True

# Display settings
RESIDUAL_LIMIT = 0.20
MODEL_CMAP = "inferno"
RESIDUAL_CMAP = "coolwarm"


def load_original_module(script_path):
    if not script_path.is_file():
        raise FileNotFoundError(
            f"Cannot find the original script:\n{script_path}\n"
            "Put this interactive script next to it or edit ORIGINAL_SCRIPT."
        )
    spec = importlib.util.spec_from_file_location("original_psf_fit_model", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_stack(path, n_frames=None):
    stack = np.asarray(tifffile.imread(path), dtype=np.float64)
    stack = np.squeeze(stack)[SELECTED_FRAMES,:,:]

    if stack.ndim != 3:
        raise ValueError(f"Expected a 3-D TIFF stack, got shape {stack.shape}")

    # Convert to (frames, y, x).
    if stack.shape[1:] == (128, 128):
        pass
    elif stack.shape[:2] == (128, 128):
        stack = np.moveaxis(stack, -1, 0)
    else:
        raise ValueError(
            "Expected TIFF dimensions (frames, 128, 128) or (128, 128, frames); "
            f"got {stack.shape}"
        )

    if n_frames is not None:
        stack = stack[:int(n_frames)]

    if not np.isfinite(stack).all():
        stack = np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0)
    return stack


def main():
    m = load_original_module(ORIGINAL_SCRIPT)

    # Locate the measured stack.
    if MEASURED_TIFF is not None:
        tiff_path = Path(MEASURED_TIFF)
    else:
        tiff_path = m.locate_input()
    if not tiff_path.is_file():
        raise FileNotFoundError(tiff_path)

    measured_raw = read_stack(tiff_path, N_FRAMES)
    n_frames = measured_raw.shape[0]
    if n_frames < 1:
        raise ValueError("The TIFF contains no frames.")

    # Configure the imported model to simulate the same number of frames.
    m.FRAME_OFFSETS_MM = np.arange(n_frames, dtype=float) * FRAME_STEP_MM
    m.FIT_PUPIL_DIAMETER = False
    m.FIT_GAUSSIAN_BLUR = True
    m.ESTIMATE_AND_ACCOUNT_FOR_FRAME_CENTERS = True
    m.FIT_FRAME_CENTER_CORRECTIONS = False
    m.FIT_COEFFICIENTS = [
        "spherical_Z40",
        "astigmatism_0_90",
        "astigmatism_45",
        "coma_x",
        "coma_y",
    ]

    # Use the same common background subtraction / normalization as the fit.
    data, removed_backgrounds, data_scale = m.normalize_measured_stack(measured_raw)

    # Reuse the final aligned centers from the previous fit, if available.
    centers = None
    # alignment_json = Path(m.OUTPUT_DIR) / "fit_results.json"
    alignment_json = Path(r"C:\Users\lab\Documents\Ondrej\python\zernike_psf_fit_results_fixed_postfit_alignment_Monte_Carlo_AC254-150-B-ML_CurvedToSource-distCollim\PYTHON_SCRIPT\PYTHON_SCRIPT_2026-12-01_09-21-54\fit_results.json")
    if REUSE_SAVED_ALIGNMENT and alignment_json.is_file():
        try:
            centers, saved = m.load_fixed_alignment_from_json(
                alignment_json, expected_nframes=n_frames
            )
            print(f"Reusing saved final frame centers from: {alignment_json}")
        except Exception as exc:
            print(f"Could not reuse saved alignment ({exc}); estimating centers instead.")

    if centers is None:
        centers = m.estimate_all_centers_by_registration(measured_raw)
        print("Using freshly estimated frame centers.")
        print("Note: no additional per-frame post-fit translation is applied in this mode.")

    # Slider starting values. Pull the initial aberration values from the
    # original script's configured starts wherever possible.
    coeff_names = list(m.FIT_COEFFICIENTS)
    initial_coeffs = {
        name: float(m.COEFFICIENT_START_WAVES.get(name, 0.0))
        for name in coeff_names
    }
    initial_camera = float(m.CAMERA_DISTANCE_FIRST_FRAME_START_MM)
    initial_blur = float(m.GAUSSIAN_BLUR_SIGMA_START_PX)

    # Build the parameter vector in precisely the order expected by simulate_stack:
    # [first camera distance, Zernike coefficients..., Gaussian blur sigma].
    def make_params(camera_mm, coeffs):
        return np.asarray(
            [camera_mm]
            + [coeffs[name] for name in coeff_names]
            + [initial_blur],
            dtype=float,
        )

    # Initial simulation and common gain.
    model0, _ = m.simulate_stack(make_params(initial_camera, initial_coeffs), centers)
    gain0, residual0 = m.fit_common_gain_and_residual(model0, data)
    fitted0 = gain0 * model0
    rmse0 = float(np.sqrt(np.mean(residual0**2)))

    # Figure layout: three image rows plus six sliders and a reset button.
    fig = plt.figure(figsize=(max(15, 1.55 * n_frames), 9.5))
    gs = fig.add_gridspec(
        4, n_frames,
        height_ratios=[1, 1, 1, 0.10],
        left=0.055, right=0.99, top=0.88, bottom=0.31,
        wspace=0.04, hspace=0.18,
    )
    axes = np.empty((3, n_frames), dtype=object)
    for r in range(3):
        for c in range(n_frames):
            axes[r, c] = fig.add_subplot(gs[r, c])

    measured_vmax = max(float(np.percentile(np.maximum(data, 0), 99.95)), 1e-8)
    measured_vmax_arr = np.max(np.max(data, 1),1)
    images_measured, images_model, images_residual = [], [], []
    for j, offset in enumerate(m.FRAME_OFFSETS_MM):
        im0 = axes[0, j].imshow(
            # data[j], origin="lower", cmap=MODEL_CMAP, vmin=0, vmax=measured_vmax
            data[j], origin="lower", cmap=MODEL_CMAP, vmin=0, vmax=measured_vmax_arr[j]
        )
        im1 = axes[1, j].imshow(
            # fitted0[j], origin="lower", cmap=MODEL_CMAP, vmin=0, vmax=measured_vmax
            fitted0[j], origin="lower", cmap=MODEL_CMAP, vmin=0, vmax=measured_vmax_arr[j]
        )
        im2 = axes[2, j].imshow(
            residual0[j], origin="lower", cmap=RESIDUAL_CMAP,
            vmin=-RESIDUAL_LIMIT, vmax=RESIDUAL_LIMIT,
        )
        images_measured.append(im0)
        images_model.append(im1)
        images_residual.append(im2)
        axes[0, j].set_title(f"{offset:+.0f} mm", fontsize=8)
        for r in range(3):
            axes[r, j].set_xticks([])
            axes[r, j].set_yticks([])

    axes[0, 0].set_ylabel("Measured", fontsize=9)
    axes[1, 0].set_ylabel("Simulated × gain", fontsize=9)
    axes[2, 0].set_ylabel("Residual", fontsize=9)

    title = fig.suptitle("", fontsize=11)

    # Slider axes, arranged in two columns.
    slider_specs = [
        ("Camera first frame (mm)", initial_camera,
         initial_camera - CAMERA_DISTANCE_RANGE_MM,
         initial_camera + CAMERA_DISTANCE_RANGE_MM),
        ("Spherical Z40 (waves)", initial_coeffs["spherical_Z40"],
         -ABERRATION_LIMIT_WAVES, ABERRATION_LIMIT_WAVES),
        ("Astigmatism 0/90 (waves)", initial_coeffs["astigmatism_0_90"],
         -ABERRATION_LIMIT_WAVES, ABERRATION_LIMIT_WAVES),
        ("Astigmatism 45 (waves)", initial_coeffs["astigmatism_45"],
         -ABERRATION_LIMIT_WAVES, ABERRATION_LIMIT_WAVES),
        ("Coma X (waves)", initial_coeffs["coma_x"],
         -ABERRATION_LIMIT_WAVES, ABERRATION_LIMIT_WAVES),
        ("Coma Y (waves)", initial_coeffs["coma_y"],
         -ABERRATION_LIMIT_WAVES, ABERRATION_LIMIT_WAVES),
    ]

    slider_axes = []
    sliders = {}
    y_positions = [0.245, 0.205, 0.165]
    for i, (label, value, vmin, vmax) in enumerate(slider_specs):
        col = 0 if i < 3 else 1
        row = i if i < 3 else i - 3
        ax = fig.add_axes([0.12 + col * 0.48, y_positions[row], 0.34, 0.018])
        slider_axes.append(ax)
        key = [
            "camera", "spherical_Z40", "astigmatism_0_90",
            "astigmatism_45", "coma_x", "coma_y"
        ][i]
        sliders[key] = Slider(
            ax=ax, label=label, valmin=vmin, valmax=vmax,
            valinit=value, valstep=0.01,
        )

    reset_ax = fig.add_axes([0.86, 0.055, 0.10, 0.045])
    reset_button = Button(reset_ax, "Reset")

    state = {"busy": False}

    def update(_=None):
        if state["busy"]:
            return
        state["busy"] = True
        try:
            camera_mm = sliders["camera"].val
            coeffs = {name: sliders[name].val for name in coeff_names}
            params = make_params(camera_mm, coeffs)

            simulated, full = m.simulate_stack(params, centers)
            gain, residual = m.fit_common_gain_and_residual(simulated, data)
            fitted = gain * simulated
            rmse = float(np.sqrt(np.mean(residual**2)))

            for j in range(n_frames):
                images_model[j].set_data(fitted[j])
                images_residual[j].set_data(residual[j])

            title.set_text(
                f"{tiff_path.name} | first camera distance={camera_mm:.3f} mm | "
                f"gain={gain:.4g} | RMSE={rmse:.5g} | "
                f"blur={initial_blur:.2f} px"
            )
            fig.canvas.draw_idle()
        finally:
            state["busy"] = False

    for slider in sliders.values():
        slider.on_changed(update)

    def reset(_event):
        for key, value in {
            "camera": initial_camera,
            **initial_coeffs,
        }.items():
            sliders[key].reset()

    reset_button.on_clicked(reset)

    title.set_text(
        f"{tiff_path.name} | first camera distance={initial_camera:.3f} mm | "
        f"gain={gain0:.4g} | RMSE={rmse0:.5g}"
    )
    fig.text(
        0.055, 0.025,
        "Residual = (best common gain × simulated stack) − measured stack. "
        "All frames share one intensity normalization and one fitted gain.",
        fontsize=8,
    )

    print(f"Measured TIFF: {tiff_path}")
    print(f"Stack shape: {measured_raw.shape}")
    print(f"Frame offsets (mm): {m.FRAME_OFFSETS_MM.tolist()}")
    print(f"Reference focus: {m.REFERENCE_FOCUS_MM:.6f} mm")
    print(f"Fixed pupil diameter: {m.PUPIL_DIAMETER_FIXED_MM:.4f} mm")
    print(f"Removed border medians: {removed_backgrounds}")
    print("Zernike sliders are RMS-normalized waves at the model wavelength.")
    print("Close the plot window to exit.")
    plt.show()


if __name__ == "__main__":
    main()
