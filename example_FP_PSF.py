# -*- coding: utf-8 -*-
"""
Fourier-ptychography-style phase retrieval for a telescope pupil

Goal
----
Recover the complex pupil:

    P(x,y) = A(x,y) * exp(i*phi(x,y))

from several measured PSFs acquired at different known defocus
positions.

This is an iterative Fourier phase-retrieval / ptychographic-style
algorithm.

IMPORTANT
---------
This example assumes:

    1. All PSFs have the same sampling.
    2. The telescope pupil is known.
    3. The defocus distances are known.
    4. The PSFs are centered.
    5. The PSFs have been background-subtracted.
    6. The detector is sufficiently sampled.

The reconstructed phase is returned as:
    - radians
    - waves
    - nanometers of wavefront error

The implementation uses angular-spectrum/Fresnel propagation
between pupil and defocused image planes.

Author: example implementation
"""

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import shift
from scipy.ndimage import gaussian_filter


# ============================================================
# USER PARAMETERS
# ============================================================

# ------------------------------------------------------------
# Optical parameters
# ------------------------------------------------------------

wavelength = 550e-9          # wavelength [m]

D = 1.0                      # telescope diameter [m]

focal_length = 10.0          # telescope focal length [m]

# ------------------------------------------------------------
# Detector / pupil sampling
# ------------------------------------------------------------

N = 512

# Physical sampling in the pupil plane [m/pixel]
# For a pupil of diameter D:
dx_pupil = D / 360

# ------------------------------------------------------------
# Reconstruction parameters
# ------------------------------------------------------------

iterations = 100

# Update strength
alpha = 0.5

# Avoid division by zero
eps = 1e-12

# ------------------------------------------------------------
# Defocus positions
# ------------------------------------------------------------

# IMPORTANT:
#
# These are physical longitudinal detector displacements
# relative to the nominal focal plane.
#
# Example: images taken at:
#
#       -10 mm
#        -5 mm
#         0 mm
#        +5 mm
#       +10 mm
#
# Units: meters

defocus_positions = np.array([
    -0.010,
    -0.005,
     0.000,
     0.005,
     0.010
])


# ============================================================
# CREATE TELESCOPE PUPIL
# ============================================================

y, x = np.indices((N, N))

cx = (N - 1) / 2
cy = (N - 1) / 2

x = (x - cx) * dx_pupil
y = (y - cy) * dx_pupil

r = np.sqrt(x**2 + y**2)

# Circular unobstructed telescope aperture
pupil_mask = r <= D / 2


# ============================================================
# OPTIONAL CENTRAL OBSTRUCTION
# ============================================================

# Set to zero if there is no central obstruction.
central_obstruction_ratio = 0#0.20

central_obstruction_radius = (
    central_obstruction_ratio * D / 2
)

pupil_mask &= (
    r >= central_obstruction_radius
)


# ============================================================
# PUPIL AMPLITUDE
# ============================================================

# Start with a known pupil amplitude.

pupil_amplitude = pupil_mask.astype(float)


# ============================================================
# PROPAGATION FUNCTIONS
# ============================================================

def fresnel_propagate(field, z, wavelength, dx):
    """
    Fresnel propagation using the transfer-function method.

    field:
        complex field in input plane

    z:
        propagation distance [m]

    wavelength:
        wavelength [m]

    dx:
        pixel size [m]
    """

    n = field.shape[0]

    fx = np.fft.fftfreq(n, d=dx)
    fy = np.fft.fftfreq(n, d=dx)

    FX, FY = np.meshgrid(fx, fy)

    # Fresnel transfer function
    H = np.exp(
        -1j * np.pi * wavelength * z *
        (FX**2 + FY**2)
    )

    F = np.fft.fft2(field)

    propagated = np.fft.ifft2(F * H)

    return propagated


# ============================================================
# PUPIL -> FOCAL PLANE
# ============================================================

def pupil_to_focus(pupil):
    """
    Fraunhofer propagation from telescope pupil
    to nominal focal plane.

    This is sufficient for the basic algorithm.
    """

    field = np.fft.fftshift(
        np.fft.fft2(
            np.fft.ifftshift(pupil)
        )
    )

    return field


# ============================================================
# FOCAL PLANE -> PUPIL
# ============================================================

def focus_to_pupil(field):
    """
    Inverse Fraunhofer propagation.
    """

    pupil = np.fft.fftshift(
        np.fft.ifft2(
            np.fft.ifftshift(field)
        )
    )

    return pupil


# ============================================================
# DEFOCUSED FORWARD MODEL
# ============================================================

def pupil_to_defocused_psf(pupil, z):
    """
    Generate PSF for a defocus position z.

    z is longitudinal detector displacement.

    NOTE:
    This simplified model propagates the pupil field by z.
    For a high-NA system or large defocus this should be replaced
    by a more rigorous optical propagation model.
    """

    focal_field = pupil_to_focus(pupil)

    if abs(z) < 1e-15:
        field = focal_field

    else:
        field = fresnel_propagate(
            focal_field,
            z,
            wavelength,
            dx_pupil
        )

    return field


# ============================================================
# LOAD YOUR MEASURED PSFs
# ============================================================

"""
Replace this section with your real data.

For example:

psfs = np.load("telescope_psfs.npy")

Expected shape:

    psfs.shape = (number_of_psfs, N, N)

For example:

    (5, 512, 512)

The order MUST correspond to:

    defocus_positions

"""

USE_SYNTHETIC_DATA = True


# ============================================================
# SYNTHETIC DATA FOR TESTING
# ============================================================

if USE_SYNTHETIC_DATA:

    print("Generating synthetic PSF measurements...")

    # --------------------------------------------------------
    # Create an artificial wavefront
    # --------------------------------------------------------

    rho = r / (D / 2)

    theta = np.arctan2(y, x)

    true_phase = np.zeros_like(rho)

    # Defocus
    true_phase += (
        0.8 *
        (2 * rho**2 - 1)
    )

    # Astigmatism
    true_phase += (
        0.5 *
        rho**2 *
        np.cos(2 * theta)
    )

    # Coma
    true_phase += (
        0.35 *
        (3*rho**3 - 2*rho) *
        np.cos(theta)
    )

    # Trefoil
    true_phase += (
        0.15 *
        rho**3 *
        np.cos(3*theta)
    )

    true_phase[~pupil_mask] = 0

    # True complex pupil
    true_pupil = (
        pupil_amplitude *
        np.exp(1j * true_phase)
    )

    measured_psfs = []

    for z in defocus_positions:

        field = pupil_to_defocused_psf(
            true_pupil,
            z
        )

        intensity = np.abs(field)**2

        intensity /= np.sum(intensity)

        measured_psfs.append(intensity)

    measured_psfs = np.array(
        measured_psfs
    )

else:

    # --------------------------------------------------------
    # LOAD REAL DATA
    # --------------------------------------------------------

    measured_psfs = np.load(
        "telescope_psfs.npy"
    )

    measured_psfs = measured_psfs.astype(float)

    # Remove negative values
    measured_psfs = np.maximum(
        measured_psfs,
        0
    )

    # Normalize each PSF
    for k in range(len(measured_psfs)):

        measured_psfs[k] /= (
            np.sum(measured_psfs[k])
            + eps
        )


# ============================================================
# CHECK DATA
# ============================================================

number_of_psfs = len(
    measured_psfs
)

print()
print("Number of PSFs:", number_of_psfs)
print("PSF dimensions:", measured_psfs.shape)


if measured_psfs.shape[1] != N:
    raise ValueError(
        "PSF dimensions do not match N."
    )


# ============================================================
# INITIAL PUPIL ESTIMATE
# ============================================================

# Start with zero phase.

phase = np.zeros(
    (N, N)
)

pupil = (
    pupil_amplitude *
    np.exp(1j * phase)
)


# ============================================================
# MAIN ITERATIVE PHASE RETRIEVAL
# ============================================================

error_history = []


for iteration in range(iterations):

    total_error = 0.0

    # --------------------------------------------------------
    # Cycle through all measured PSFs
    # --------------------------------------------------------

    for k in range(number_of_psfs):

        z = defocus_positions[k]

        measured_intensity = (
            measured_psfs[k]
        )

        measured_amplitude = np.sqrt(
            measured_intensity
        )

        # ----------------------------------------------------
        # Forward propagation
        # ----------------------------------------------------

        predicted_field = (
            pupil_to_defocused_psf(
                pupil,
                z
            )
        )

        predicted_amplitude = (
            np.abs(predicted_field)
        )

        # ----------------------------------------------------
        # Calculate current error
        # ----------------------------------------------------

        error = np.mean(
            (
                predicted_amplitude
                -
                measured_amplitude
            )**2
        )

        total_error += error

        # ----------------------------------------------------
        # Fourier amplitude constraint
        #
        # Keep calculated phase but replace
        # calculated amplitude by measured amplitude.
        # ----------------------------------------------------

        predicted_phase = np.angle(
            predicted_field
        )

        corrected_field = (
            measured_amplitude *
            np.exp(1j * predicted_phase)
        )

        # ----------------------------------------------------
        # Propagate corrected field back
        # ----------------------------------------------------

        if abs(z) < 1e-15:

            corrected_focal_field = (
                corrected_field
            )

        else:

            corrected_focal_field = (
                fresnel_propagate(
                    corrected_field,
                    -z,
                    wavelength,
                    dx_pupil
                )
            )

        corrected_pupil = (
            focus_to_pupil(
                corrected_focal_field
            )
        )

        # ----------------------------------------------------
        # Pupil update
        # ----------------------------------------------------

        pupil_update = (
            corrected_pupil
            -
            pupil
        )

        pupil += (
            alpha *
            pupil_update
        )

        # ----------------------------------------------------
        # Enforce known telescope aperture
        # ----------------------------------------------------

        pupil = (
            pupil_amplitude *
            np.exp(
                1j * np.angle(pupil)
            )
        )

    # --------------------------------------------------------
    # Record error
    # --------------------------------------------------------

    mean_error = (
        total_error /
        number_of_psfs
    )

    error_history.append(
        mean_error
    )

    # --------------------------------------------------------
    # Print progress
    # --------------------------------------------------------

    if (
        iteration == 0
        or
        (iteration + 1) % 10 == 0
    ):

        print(
            "Iteration %4d / %4d    Error = %.6e"
            %
            (
                iteration + 1,
                iterations,
                mean_error
            )
        )


# ============================================================
# EXTRACT RETRIEVED PHASE
# ============================================================

retrieved_phase = np.angle(
    pupil
)


# ============================================================
# REMOVE PISTON
# ============================================================

phase_values = (
    retrieved_phase[pupil_mask]
)

piston = np.mean(
    phase_values
)

retrieved_phase -= piston


# ============================================================
# PHASE UNWRAPPING
# ============================================================

"""
np.angle() gives phase in [-pi, pi].

For visualization of a continuous wavefront we can unwrap it.

The 2-D unwrapping below is performed sequentially.
For difficult wavefronts, consider using a dedicated 2-D
phase-unwrapping package.
"""

unwrapped_phase = np.unwrap(
    np.unwrap(
        retrieved_phase,
        axis=0
    ),
    axis=1
)

unwrapped_phase[~pupil_mask] = np.nan


# ============================================================
# WAVEFRONT CONVERSION
# ============================================================

# Phase [rad] -> waves
wavefront_waves = (
    unwrapped_phase /
    (2 * np.pi)
)

# Phase [rad] -> nanometers
wavefront_nm = (
    unwrapped_phase /
    (2 * np.pi)
    *
    wavelength
    *
    1e9
)


# ============================================================
# RMS WAVEFRONT
# ============================================================

valid = pupil_mask

rms_rad = np.std(
    unwrapped_phase[valid]
)

rms_waves = (
    rms_rad /
    (2 * np.pi)
)

rms_nm = (
    rms_waves *
    wavelength *
    1e9
)


print()
print("==========================================")
print("RECONSTRUCTED WAVEFRONT")
print("==========================================")
print(
    "RMS phase      : %.5f rad"
    % rms_rad
)
print(
    "RMS wavefront  : %.5f waves"
    % rms_waves
)
print(
    "RMS wavefront  : %.3f nm"
    % rms_nm
)


# ============================================================
# RECONSTRUCTED PSFs
# ============================================================

reconstructed_psfs = []

for z in defocus_positions:

    field = pupil_to_defocused_psf(
        pupil,
        z
    )

    psf = np.abs(field)**2

    psf /= (
        np.sum(psf)
        + eps
    )

    reconstructed_psfs.append(
        psf
    )

reconstructed_psfs = np.array(
    reconstructed_psfs
)


# ============================================================
# DISPLAY CONVERGENCE
# ============================================================

plt.figure(figsize=(6, 4))

plt.semilogy(
    error_history
)

plt.xlabel("Iteration")
plt.ylabel("Amplitude error")
plt.title("Phase retrieval convergence")

plt.grid(True)

plt.tight_layout()


# ============================================================
# DISPLAY MEASURED PSFs
# ============================================================

fig, axes = plt.subplots(
    1,
    number_of_psfs,
    figsize=(4 * number_of_psfs, 4)
)

if number_of_psfs == 1:
    axes = [axes]

for k, ax in enumerate(axes):

    ax.imshow(
        np.log10(
            measured_psfs[k] + 1e-12
        ),
        cmap="inferno"
    )

    ax.set_title(
        "Measured\nz = %.1f mm"
        %
        (
            defocus_positions[k] * 1000
        )
    )

    ax.axis("off")

plt.tight_layout()


# ============================================================
# DISPLAY RECONSTRUCTED PSFs
# ============================================================

fig, axes = plt.subplots(
    1,
    number_of_psfs,
    figsize=(4 * number_of_psfs, 4)
)

if number_of_psfs == 1:
    axes = [axes]

for k, ax in enumerate(axes):

    ax.imshow(
        np.log10(
            reconstructed_psfs[k]
            + 1e-12
        ),
        cmap="inferno"
    )

    ax.set_title(
        "Retrieved\nz = %.1f mm"
        %
        (
            defocus_positions[k] * 1000
        )
    )

    ax.axis("off")

plt.tight_layout()


# ============================================================
# DISPLAY RETRIEVED PUPIL PHASE
# ============================================================

plt.figure(figsize=(7, 6))

phase_plot = (
    retrieved_phase.copy()
)

phase_plot[~pupil_mask] = np.nan

im = plt.imshow(
    phase_plot,
    cmap="RdBu_r"
)

plt.colorbar(
    im,
    label="Phase [rad]"
)

plt.title(
    "Retrieved Telescope Pupil Phase"
)

plt.xlabel("Pupil pixel")
plt.ylabel("Pupil pixel")

plt.tight_layout()


# ============================================================
# DISPLAY UNWRAPPED WAVEFRONT
# ============================================================

plt.figure(figsize=(7, 6))

im = plt.imshow(
    wavefront_nm,
    cmap="RdBu_r"
)

plt.colorbar(
    im,
    label="Wavefront [nm]"
)

plt.title(
    "Retrieved Telescope Wavefront"
)

plt.xlabel("Pupil pixel")
plt.ylabel("Pupil pixel")

plt.tight_layout()


# ============================================================
# OPTIONAL: DISPLAY TRUE PHASE FOR SYNTHETIC TEST
# ============================================================

if USE_SYNTHETIC_DATA:

    plt.figure(figsize=(7, 6))

    true_phase_plot = (
        true_phase.copy()
    )

    true_phase_plot[~pupil_mask] = np.nan

    im = plt.imshow(
        true_phase_plot,
        cmap="RdBu_r"
    )

    plt.colorbar(
        im,
        label="Phase [rad]"
    )

    plt.title(
        "TRUE Synthetic Wavefront"
    )

    plt.xlabel("Pupil pixel")
    plt.ylabel("Pupil pixel")

    plt.tight_layout()


# ============================================================
# FINISH
# ============================================================

plt.show()
