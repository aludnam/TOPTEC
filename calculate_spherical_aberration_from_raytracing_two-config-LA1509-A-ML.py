# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 10:33:12 2026

@author: lab
"""


import numpy as np

# ============================================================
# Lens and experiment parameters (all distances in mm)
# ============================================================
R = 51.5
t = 3.6
# s = 340.0
s = 2000.0
wavelength_mm = 540e-6
wavelength_nm = 540.0
D = 22.86
n_samples = 10001

# SCHOTT N-BK7 Sellmeier coefficients
B = np.array([1.03961212, 0.231792344, 1.01046945])
C = np.array([0.00600069867, 0.0200179144, 103.560653])

lam_um = wavelength_mm * 1e3
n = np.sqrt(1 + np.sum(B * lam_um**2 / (lam_um**2 - C)))

# ============================================================
# Zernike fit: piston, defocus Z20, primary spherical Z40
# Orthonormal Zernikes over a uniformly illuminated circular pupil
# ============================================================
rho = np.linspace(0.0, 1.0, n_samples)

Z20 = np.sqrt(3.0) * (2.0 * rho**2 - 1.0)
Z40 = np.sqrt(5.0) * (6.0 * rho**4 - 6.0 * rho**2 + 1.0)

A = np.column_stack([
    np.ones_like(rho),
    Z20,
    Z40
])

weights = 2.0 * rho
sqrt_weights = np.sqrt(weights)

def fit_zernikes(opl, label):
    """Fit OPD in waves and return RMS Zernike coefficients."""

    waves = (opl - opl[0]) / wavelength_mm

    coeff, *_ = np.linalg.lstsq(
        A * sqrt_weights[:, None],
        waves * sqrt_weights,
        rcond=None
    )

    piston, defocus, spherical = coeff

    # Because Z40 is orthonormal, abs(spherical) is
    # the RMS contribution of primary spherical aberration.
    spherical_rms_waves = abs(spherical)
    spherical_rms_nm = spherical_rms_waves * wavelength_nm

    # Total residual after removing piston and defocus
    residual = waves - (
        piston + defocus * Z20 + spherical * Z40
    )
    residual_rms = np.sqrt(
        np.sum(weights * residual**2) / np.sum(weights)
    )

    print(f"\n{label}")
    print("-" * 55)
    print(f"Paraxial image plane:       {z_image:.6f} mm")
    print(f"Defocus Z20:                {defocus:+.6f} waves")
    print(f"Signed spherical Z40:       {spherical:+.6f} waves")
    print(f"Spherical aberration RMS:   {spherical_rms_waves:.6f} waves")
    print(f"Spherical aberration RMS:   {spherical_rms_nm:.2f} nm")
    print(f"Residual after Z40 fit:      {residual_rms:.6f} waves")

    return {
        "defocus": defocus,
        "spherical": spherical,
        "spherical_rms_waves": spherical_rms_waves,
        "spherical_rms_nm": spherical_rms_nm,
        "residual_rms": residual_rms
    }


# ============================================================
# Configuration 1:
# Curved surface toward pinhole
# Light enters curved surface and exits flat surface
# ============================================================
def curved_toward_pinhole():

    r = rho * D / 2.0

    sag = R - np.sqrt(R**2 - r**2)

    # Incident ray from pinhole to curved surface
    alpha = np.arctan2(r, s + sag)

    # Curved surface normal
    normal = -np.arcsin(r / R)

    # Refraction air -> glass
    theta_inside = normal + np.arcsin(
        np.sin(alpha - normal) / n
    )

    # Intersection with flat rear surface
    x_rear = r + (t - sag) * np.tan(theta_inside)

    # Paraxial image plane
    alpha_per_r = 1.0 / s
    beta_per_r = (
        alpha_per_r - (n - 1.0) / R
    ) / n

    gamma_per_r = n * beta_per_r
    x_rear_per_r = 1.0 + t * beta_per_r

    z_image = t - x_rear_per_r / gamma_per_r

    # Optical path lengths
    opl_object = np.sqrt((s + sag)**2 + r**2)

    opl_glass = n * np.sqrt(
        (x_rear - r)**2 + (t - sag)**2
    )

    opl_output = np.sqrt(
        x_rear**2 + (z_image - t)**2
    )

    opl = opl_object + opl_glass + opl_output

    # Marginal ray focus for LSA
    theta_out = np.arcsin(n * np.sin(theta_inside))
    z_focus = t - x_rear / np.tan(theta_out)

    return z_image, z_focus[-1], opl


# ============================================================
# Configuration 2:
# Curved surface toward camera
# Light enters flat surface and exits curved surface
# ============================================================
def curved_toward_camera():

    r = rho * D / 2.0

    # Entrance surface is flat.
    # Incident rays travel from pinhole toward flat surface.
    alpha = np.arctan2(r, s)

    # Refraction air -> glass at flat surface
    theta_inside = np.arcsin(np.sin(alpha) / n)

    # Find intersection with curved exit surface.
    # Coordinates are measured from the front flat vertex.
    #
    # Curved surface sag relative to the flat entrance plane:
    # z_surface = t - sag(r_surface)
    #
    # Solve ray/sphere intersection using Newton iteration.

    z_surface = np.full_like(r, t)

    for _ in range(30):
        r_surface = r + z_surface * np.tan(theta_inside)
        sag_surface = R - np.sqrt(R**2 - r_surface**2)

        f = z_surface - (t - sag_surface)

        derivative = (
            1.0
            - r_surface / np.sqrt(R**2 - r_surface**2)
            * np.tan(theta_inside)
        )

        z_surface -= f / derivative

    r_surface = r + z_surface * np.tan(theta_inside)
    sag_surface = R - np.sqrt(R**2 - r_surface**2)

    # Surface normal at curved exit surface
    normal = np.arcsin(r_surface / R)

    # Refraction glass -> air
    theta_out = normal + np.arcsin(
        n * np.sin(theta_inside - normal)
    )

    # Paraxial image plane from the front flat vertex.
    # Paraxial ray enters flat surface with angle alpha/n.
    # It exits curved surface with additional refraction.
    alpha_per_r = 1.0 / s
    beta_per_r = alpha_per_r / n

    # At the curved exit surface, the paraxial normal angle
    # is approximately r_surface/R.
    r_surface_per_r = 1.0 + t * beta_per_r
    theta_out_per_r = (
        n * beta_per_r
        - (n - 1.0) * r_surface_per_r / R
    )

    z_image = t - r_surface_per_r / theta_out_per_r

    # Optical path lengths
    opl_object = np.sqrt(s**2 + r**2)

    opl_glass = n * np.sqrt(
        (r_surface - r)**2 + z_surface**2
    )

    opl_output = np.sqrt(
        r_surface**2 + (z_image - z_surface)**2
    )

    opl = opl_object + opl_glass + opl_output

    # Marginal ray focus
    z_focus = (
        z_surface
        - r_surface / np.tan(theta_out)
    )

    return z_image, z_focus[-1], opl


# ============================================================
# Run both configurations
# ============================================================
print("=" * 65)
print("LA1509-A-ML: SPHERICAL ABERRATION COMPARISON")
print("=" * 65)
print(f"N-BK7 refractive index at {wavelength_nm:.0f} nm: {n:.9f}")
print(f"Object distance: {s:.2f} mm")
print(f"Pupil diameter: {D:.2f} mm")
print(f"Wavelength: {wavelength_nm:.1f} nm")

results = {}

for name, function in [
    ("CURVED TOWARD PINHOLE", curved_toward_pinhole),
    ("CURVED TOWARD CAMERA", curved_toward_camera)
]:

    z_image, z_marginal, opl = function()

    # Make z_image available to fit_zernikes for reporting
    results[name] = {
        "z_image": z_image,
        "z_marginal": z_marginal,
    }

    print(f"\nLongitudinal spherical aberration: "
          f"{z_image - z_marginal:+.6f} mm")

    # Fit Zernikes at this configuration's own paraxial image plane
    z_image_for_fit = z_image
    fit = fit_zernikes(opl, name)

    results[name].update(fit)

# ============================================================
# Summary
# ============================================================
a = results["CURVED TOWARD PINHOLE"]["spherical_rms_waves"]
b = results["CURVED TOWARD CAMERA"]["spherical_rms_waves"]

print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)

print(f"Curved toward pinhole: {a:.6f} waves RMS "
      f"({a * wavelength_nm:.2f} nm RMS)")

print(f"Curved toward camera:  {b:.6f} waves RMS "
      f"({b * wavelength_nm:.2f} nm RMS)")

if a > 0:
    print(f"Ratio (camera / pinhole): {b / a:.3f}")
