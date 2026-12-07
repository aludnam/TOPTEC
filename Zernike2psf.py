# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import factorial


# ============================================================
# ZERNIKE POLYNOMIALS
# coefficients = {
#     4: 0.20,   # defocus
#     5: 0.10,   # astigmatism
#     7: 0.15,   # coma
# }
# The values are waves RMS/amplitude according to the polynomial normalization used here. The first few Noll modes are:

# Noll	n	m	Aberration
# 1	0	0	piston
# 2	1	1	tilt
# 3	1	-1	tilt
# 4	2	0	defocus
# 5	2	-2	astigmatism
# 6	2	2	astigmatism
# 7	3	-1	coma
# 8	3	1	coma
# 9	3	-3	trefoil
# 10	3	3	trefoil
# 11	4	0	spherical

# For example, to simulate pure spherical aberration:

# coefficients = {
#     11: 0.25
# }
# ============================================================

def zernike_radial(n, m, rho):
    """
    Radial Zernike polynomial R_n^m(rho).

    n : radial order
    m : azimuthal order (absolute value)
    rho : normalized radial coordinate, 0 <= rho <= 1
    """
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


def zernike(n, m, rho, theta):
    """
    Full Zernike polynomial.

    For m >= 0:
        Z = R_n^m(rho) * cos(m theta)

    For m < 0:
        Z = R_n^|m|(rho) * sin(|m| theta)
    """
    R = zernike_radial(n, abs(m), rho)

    if m >= 0:
        return R * np.cos(m * theta)
    else:
        return R * np.sin(abs(m) * theta)


# ============================================================
# NOLL INDEX -> (n,m)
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
# ZERNIKE WAVEFRONT
# ============================================================

def make_zernike_wavefront(
    rho,
    theta,
    coefficients,
    noll=True
):
    """
    Create a wavefront from Zernike coefficients.

    coefficients:
        dictionary {Noll_index: coefficient}

    Coefficients are in units of waves.

    Example:
        {
            4: 0.2,   # defocus
            5: 0.1,   # astigmatism
            7: 0.15,  # coma
        }
    """

    wavefront = np.zeros_like(rho, dtype=float)

    for index, coefficient in coefficients.items():

        if noll:
            n, m = noll_to_nm(index)
        else:
            raise NotImplementedError

        Z = zernike(n, m, rho, theta)

        wavefront += coefficient * Z

    return wavefront


# ============================================================
# PSF SIMULATION
# ============================================================

def simulate_psf(
    N=512,
    pupil_radius=1.0,
    wavelength=550e-9,
    NA=0.25,
    zernike_coefficients=None,
    oversampling=2
):
    """
    Simulate PSF from an aberrated pupil.

    Parameters
    ----------
    N : int
        Number of pixels across the computational grid.

    pupil_radius : float
        Radius of the normalized pupil.

    wavelength : float
        Wavelength in meters.

    NA : float
        Numerical aperture.

    zernike_coefficients : dict
        Zernike coefficients in waves, using Noll indexing.

    oversampling : int
        Zero-padding factor.

    Returns
    -------
    psf : 2D array
        Normalized intensity PSF.

    wavefront : 2D array
        Aberrated wavefront in waves.

    pupil : 2D complex array
        Complex pupil function.

    x_psf : 1D array
        PSF coordinate in micrometers.
    """

    if zernike_coefficients is None:
        zernike_coefficients = {}

    # --------------------------------------------------------
    # Coordinate system in pupil plane
    # --------------------------------------------------------

    x = np.linspace(-1.0, 1.0, N)
    y = np.linspace(-1.0, 1.0, N)

    X, Y = np.meshgrid(x, y)

    rho = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y, X)

    aperture = rho <= pupil_radius

    # --------------------------------------------------------
    # Zernike wavefront
    # --------------------------------------------------------

    wavefront = make_zernike_wavefront(
        rho,
        theta,
        zernike_coefficients
    )

    wavefront *= aperture

    # --------------------------------------------------------
    # Convert wavefront in waves -> phase in radians
    # --------------------------------------------------------

    phase = 2 * np.pi * wavefront

    # --------------------------------------------------------
    # Complex pupil function
    #
    # P(x,y) = A(x,y) exp(i phi(x,y))
    # --------------------------------------------------------

    pupil = aperture.astype(complex) * np.exp(1j * phase)

    # --------------------------------------------------------
    # Zero padding
    # --------------------------------------------------------

    Nfft = N * oversampling

    padded_pupil = np.zeros((Nfft, Nfft), dtype=complex)

    start = (Nfft - N) // 2
    end = start + N

    padded_pupil[start:end, start:end] = pupil

    # --------------------------------------------------------
    # Fourier transform -> focal plane
    # --------------------------------------------------------

    field = np.fft.fftshift(
        np.fft.fft2(
            np.fft.ifftshift(padded_pupil)
        )
    )

    # --------------------------------------------------------
    # Intensity
    # --------------------------------------------------------

    psf = np.abs(field)**2

    # Normalize
    psf /= psf.max()

    # --------------------------------------------------------
    # Physical focal-plane coordinates
    #
    # Approximate relation:
    #
    # x_focal = lambda * f * fx
    #
    # with NA = D/(2f)
    # --------------------------------------------------------

    # Normalized PSF coordinate
    dx_pupil = 2.0 / N

    fx = np.fft.fftshift(
        np.fft.fftfreq(Nfft, d=dx_pupil)
    )

    # Pupil coordinate is normalized to radius = 1.
    # Physical pupil radius corresponds to NA.
    #
    # x = lambda/(2*NA) * normalized Fourier coordinate

    x_psf = wavelength / (2 * NA) * fx

    # Convert to micrometers
    x_psf_um = x_psf * 1e6

    return psf, wavefront, pupil, x_psf_um

def z4_to_defocus(z4, wavelength, NA):
    """
    Convert your Z4 coefficient (waves) to axial camera displacement.

    Your Z4 is:
        Z4 = 2*rho^2 - 1
    """
    return 4 * wavelength * z4 / NA**2

def add_camera_noise(
    image,
    photons_per_unit=1000,
    read_noise_e=5.0,
    gain_e_per_adu=1.0,
    bias_adu = 0,
    rng=None,
):
    """
    Add Poisson shot noise + Gaussian read-out noise to a simulated image. + Bias ADU = offset

    Parameters
    ----------
    image : ndarray
        Input noiseless image. Values are assumed to be normalized
        between 0 and 1 (or otherwise represent relative intensity).

    photons_per_unit : float
        Number of detected photo-electrons corresponding to image = 1.

    read_noise_e : float
        Read-out noise standard deviation in electrons RMS.

    gain_e_per_adu : float
        Conversion gain: electrons per ADU.

    rng : np.random.Generator, optional
        Random-number generator.

    Returns
    -------
    noisy_image : ndarray
        Simulated image including shot and read noise.
    """

    if rng is None:
        rng = np.random.default_rng()

    image = np.asarray(image, dtype=float)

    # Prevent negative photon counts
    image = np.clip(image, 0, None)

    # Expected number of photo-electrons
    expected_electrons = image * photons_per_unit

    # Poisson shot noise
    electrons_after_shot = rng.poisson(expected_electrons)

    # Gaussian read-out noise
    read_noise = rng.normal(
        loc=0.0,
        scale=read_noise_e,
        size=image.shape
    )

    # Total signal in electrons
    electrons_noisy = electrons_after_shot + read_noise

    # Convert electrons back to ADU / image units
    noisy_adu = electrons_noisy / gain_e_per_adu + bias_adu
    noisy_adu = np.clip(noisy_adu, 0, None)

    return noisy_adu


# ============================================================
# EXAMPLE
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Define Zernike aberrations
    #
    # Coefficients are in WAVES.
    # --------------------------------------------------------

    coefficients = {
        4: 0.6,   # defocus
        5: 0.0,   # astigmatism
        # 7: 0.606,
        # 8: 0.606
        11: 0.1,  # spherical aberration
    }

    # --------------------------------------------------------
    # Simulate
    # --------------------------------------------------------

    psf, wavefront, pupil, x = simulate_psf(
        N=512,
        wavelength=550e-9,
        NA=0.25,
        zernike_coefficients=coefficients,
        oversampling=4
    )

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # --------------------------------------------------------
    # Wavefront
    # --------------------------------------------------------

    im0 = axes[0].imshow(
        wavefront,
        extent=[-1, 1, -1, 1],
        cmap="RdBu_r"
    )

    axes[0].set_title("Aberrated wavefront")
    axes[0].set_xlabel("Pupil x")
    axes[0].set_ylabel("Pupil y")

    plt.colorbar(
        im0,
        ax=axes[0],
        label="Wavefront [waves]"
    )

    # --------------------------------------------------------
    # Pupil phase
    # --------------------------------------------------------

    phase = np.angle(pupil)

    im1 = axes[1].imshow(
        phase,
        extent=[-1, 1, -1, 1],
        cmap="twilight"
    )

    axes[1].set_title("Pupil phase")
    axes[1].set_xlabel("Pupil x")
    axes[1].set_ylabel("Pupil y")

    plt.colorbar(
        im1,
        ax=axes[1],
        label="Phase [rad]"
    )

    # --------------------------------------------------------
    # PSF
    # --------------------------------------------------------

    # Display logarithmically

    # psf_log = np.log10(psf + 1e-8)
    psf_log = psf

    # Show central region
    center = len(psf) // 2
    half_width = 100

    psf_crop = psf_log[
        center-half_width:center+half_width,
        center-half_width:center+half_width
    ]

    extent = [
        x[center-half_width],
        x[center+half_width],
        x[center-half_width],
        x[center+half_width]
    ]

    im2 = axes[2].imshow(
        psf_crop,
        extent=extent,
        cmap="inferno",
        origin="lower"
    )

    axes[2].set_title("PSF (log scale)")
    axes[2].set_xlabel("x [µm]")
    axes[2].set_ylabel("y [µm]")

    plt.colorbar(
        im2,
        ax=axes[2],
        label="log10(normalized intensity)"
    )

    plt.tight_layout()
    plt.show()
