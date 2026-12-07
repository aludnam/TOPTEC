# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

from scipy.special import factorial
from scipy.optimize import least_squares


# ============================================================
# ZERNIKE RADIAL POLYNOMIAL
# ============================================================

def zernike_radial(n, m, rho):

    m = abs(m)

    if (n - m) % 2 != 0:
        return np.zeros_like(rho)

    R = np.zeros_like(rho, dtype=float)

    for k in range((n - m) // 2 + 1):

        c = (
            (-1)**k
            * factorial(n - k)
            / (
                factorial(k)
                * factorial((n + m) // 2 - k)
                * factorial((n - m) // 2 - k)
            )
        )

        R += c * rho**(n - 2 * k)

    return R


# ============================================================
# ZERNIKE POLYNOMIAL
# ============================================================

def zernike(n, m, rho, theta):

    R = zernike_radial(n, abs(m), rho)

    if m >= 0:
        return R * np.cos(m * theta)
    else:
        return R * np.sin(abs(m) * theta)


# ============================================================
# CORRECT NOLL INDEXING
# ============================================================

def noll_to_nm(j):

    noll_map = {
        1:  (0,  0),

        2:  (1,  1),
        3:  (1, -1),

        4:  (2,  0),
        5:  (2, -2),
        6:  (2,  2),

        7:  (3, -1),
        8:  (3,  1),
        9:  (3, -3),
        10: (3,  3),

        11: (4,  0),
        12: (4,  2),
        13: (4, -2),
        14: (4,  4),
        15: (4, -4),
    }

    if j not in noll_map:
        raise ValueError(f"Noll index {j} not implemented")

    return noll_map[j]


# ============================================================
# MAKE ZERNIKE WAVEFRONT
# ============================================================

def make_zernike_wavefront(
    rho,
    theta,
    coefficients
):

    wavefront = np.zeros_like(rho, dtype=float)

    for j, coefficient in coefficients.items():

        n, m = noll_to_nm(j)

        Z = zernike(
            n,
            m,
            rho,
            theta
        )

        wavefront += coefficient * Z

    return wavefront


# ============================================================
# CREATE PUPIL COORDINATES
# ============================================================

def make_pupil(N):

    x = np.linspace(-1, 1, N)
    y = np.linspace(-1, 1, N)

    X, Y = np.meshgrid(x, y)

    rho = np.sqrt(X**2 + Y**2)

    theta = np.arctan2(Y, X)

    aperture = rho <= 1.0

    return rho, theta, aperture


# ============================================================
# CALCULATE PSF
# ============================================================

def calculate_psf(
    rho,
    theta,
    aperture,
    coefficients,
    oversampling=2
):

    # --------------------------------------------------------
    # Wavefront in waves
    # --------------------------------------------------------

    wavefront = make_zernike_wavefront(
        rho,
        theta,
        coefficients
    )

    wavefront *= aperture

    # --------------------------------------------------------
    # Convert waves -> radians
    # --------------------------------------------------------

    phase = 2 * np.pi * wavefront

    # --------------------------------------------------------
    # Complex pupil
    # --------------------------------------------------------

    pupil = (
        aperture.astype(complex)
        * np.exp(1j * phase)
    )

    # --------------------------------------------------------
    # Zero padding
    # --------------------------------------------------------

    N = pupil.shape[0]

    Nfft = N * oversampling

    padded = np.zeros(
        (Nfft, Nfft),
        dtype=complex
    )

    start = (Nfft - N) // 2
    end = start + N

    padded[
        start:end,
        start:end
    ] = pupil

    # --------------------------------------------------------
    # Fourier transform
    # --------------------------------------------------------

    field = np.fft.fftshift(
        np.fft.fft2(
            np.fft.ifftshift(padded)
        )
    )

    # --------------------------------------------------------
    # Intensity
    # --------------------------------------------------------

    psf = np.abs(field)**2

    # Normalize total energy
    psf /= np.sum(psf)

    return psf


# ============================================================
# CROP CENTRAL PSF
# ============================================================

def crop_psf(psf, size):

    N = psf.shape[0]

    center = N // 2

    half = size // 2

    return psf[
        center-half:center+half,
        center-half:center+half
    ]


# ============================================================
# GENERATE SYNTHETIC "MEASUREMENTS"
# ============================================================

def generate_measurements(
    rho,
    theta,
    aperture,
    true_aberration,
    focus_values,
    crop_size=80,
    noise_level=0.0
):

    measurements = []

    for focus in focus_values:

        # ----------------------------------------------------
        # Add known defocus to the unknown aberration
        #
        # Noll 4 = defocus
        # ----------------------------------------------------

        coefficients = true_aberration.copy()

        coefficients[4] = (
            coefficients.get(4, 0.0)
            + focus
        )

        psf = calculate_psf(
            rho,
            theta,
            aperture,
            coefficients
        )

        psf = crop_psf(
            psf,
            crop_size
        )

        # ----------------------------------------------------
        # Add noise
        # ----------------------------------------------------

        if noise_level > 0:

            noise = (
                noise_level
                * np.random.randn(*psf.shape)
            )

            psf = psf + noise

            psf = np.maximum(
                psf,
                0
            )

        # Renormalize
        psf /= np.sum(psf)

        measurements.append(psf)

    return np.array(measurements)


# ============================================================
# PHASE RETRIEVAL
# ============================================================

def recover_zernike_coefficients(
    rho,
    theta,
    aperture,
    measured_psfs,
    focus_values,
    modes_to_fit,
    crop_size=80
):

    # --------------------------------------------------------
    # Objective function
    # --------------------------------------------------------

    def residuals(parameters):

        coefficients = {}

        for i, mode in enumerate(modes_to_fit):

            coefficients[mode] = parameters[i]

        errors = []

        for measurement, focus in zip(
            measured_psfs,
            focus_values
        ):

            # -----------------------------------------------
            # Add known focus position
            # -----------------------------------------------

            test_coefficients = coefficients.copy()

            test_coefficients[4] = (
                test_coefficients.get(4, 0.0)
                + focus
            )

            # -----------------------------------------------
            # Simulated PSF
            # -----------------------------------------------

            psf = calculate_psf(
                rho,
                theta,
                aperture,
                test_coefficients
            )

            psf = crop_psf(
                psf,
                crop_size
            )

            psf /= np.sum(psf)

            # -----------------------------------------------
            # Difference between measured and simulated
            # -----------------------------------------------

            error = (
                psf - measurement
            )

            errors.extend(
                error.ravel()
            )

        return np.array(errors)

    # --------------------------------------------------------
    # Initial guess
    # --------------------------------------------------------

    initial_guess = np.zeros(
        len(modes_to_fit)
    )

    # --------------------------------------------------------
    # Optimize
    # --------------------------------------------------------

    result = least_squares(
        residuals,
        initial_guess,
        method="trf",
        verbose=2
    )

    # --------------------------------------------------------
    # Convert result to dictionary
    # --------------------------------------------------------

    recovered = {}

    for i, mode in enumerate(modes_to_fit):

        recovered[mode] = result.x[i]

    return recovered, result


# ============================================================
# MAIN EXPERIMENT
# ============================================================

if __name__ == "__main__":

    np.random.seed(1)

    # --------------------------------------------------------
    # Simulation parameters
    # --------------------------------------------------------

    N = 256

    rho, theta, aperture = make_pupil(N)

    # --------------------------------------------------------
    # THIS IS THE UNKNOWN REAL ABERRATION
    #
    # Pretend we don't know these values.
    # --------------------------------------------------------

    true_aberration = {

        4:  0.10,     # residual defocus

        7:  0.12,#0.00,     # X/Y coma
        8:  0.00,

        11: 0.1#0.25      # spherical aberration
    }

    # --------------------------------------------------------
    # Known focus positions
    #
    # These simulate taking images at different focus.
    # --------------------------------------------------------

    focus_values = [
        -0.40,
        -0.20,
         0.00,
         0.20,
         0.40
    ]

    # --------------------------------------------------------
    # Generate fake measured PSFs
    # --------------------------------------------------------

    measured_psfs = generate_measurements(
        rho,
        theta,
        aperture,
        true_aberration,
        focus_values,
        crop_size=80,
        noise_level=1e-7
    )

    print("\nSynthetic measurements generated.")
    print("Number of defocus planes:",
          len(measured_psfs))

    # ========================================================
    # NOW PRETEND WE DON'T KNOW THE ABERRATION
    # ========================================================

    # We ask the algorithm to determine:

    modes_to_fit = [
        4,      # defocus
        11,      # spherical aberration
        7,      # coma
        8,
    ]

    # --------------------------------------------------------
    # Recover coefficients
    # --------------------------------------------------------

    recovered, result = recover_zernike_coefficients(
        rho,
        theta,
        aperture,
        measured_psfs,
        focus_values,
        modes_to_fit,
        crop_size=80
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n====================================")
    print("TRUE ZERNIKE COEFFICIENTS")
    print("====================================")

    for mode in modes_to_fit:

        print(
            f"Z{mode:2d} = "
            f"{true_aberration.get(mode, 0): .6f} waves"
        )

    print("\n====================================")
    print("RECOVERED ZERNIKE COEFFICIENTS")
    print("====================================")

    for mode in modes_to_fit:

        print(
            f"Z{mode:2d} = "
            f"{recovered[mode]: .6f} waves"
        )

    # --------------------------------------------------------
    # Optimization error
    # --------------------------------------------------------

    print("\nFinal optimization cost:")
    print(result.cost)

    # ========================================================
    # CALCULATE PSF USING RECOVERED ABERRATION
    # ========================================================

    recovered_psfs = []

    for focus in focus_values:

        coefficients = recovered.copy()

        coefficients[4] = (
            coefficients.get(4, 0)
            + focus
        )

        psf = calculate_psf(
            rho,
            theta,
            aperture,
            coefficients
        )

        psf = crop_psf(
            psf,
            80
        )

        psf /= np.sum(psf)

        recovered_psfs.append(psf)

    recovered_psfs = np.array(
        recovered_psfs
    )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    fig, axes = plt.subplots(
        3,
        len(focus_values),
        figsize=(15, 8)
    )

    for i in range(len(focus_values)):

        # ----------------------------------------------------
        # Measured
        # ----------------------------------------------------

        axes[0, i].imshow(
            # np.log10(
            #     measured_psfs[i] + 1e-12
            # ), 
            measured_psfs[i],
            cmap="inferno"
        )

        axes[0, i].set_title(
            f"Measured\nfocus={focus_values[i]:.2f}"
        )

        axes[0, i].axis("off")

        # ----------------------------------------------------
        # Reconstructed
        # ----------------------------------------------------

        axes[1, i].imshow(
            # np.log10(
            #     recovered_psfs[i] + 1e-12
            # ),
            recovered_psfs[i],
            cmap="inferno"
        )

        axes[1, i].set_title(
            "Recovered"
        )

        axes[1, i].axis("off")

        # ----------------------------------------------------
        # Difference
        # ----------------------------------------------------

        difference = (
            measured_psfs[i]
            - recovered_psfs[i]
        )

        axes[2, i].imshow(
            difference,
            cmap="RdBu_r"
        )

        axes[2, i].set_title(
            "Difference"
        )

        axes[2, i].axis("off")

    plt.tight_layout()

    plt.show()
