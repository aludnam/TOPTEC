# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 10:20:24 2026

@author: lab
"""

import numpy as np

# ------------------------------------------------------------
# Lens and experiment parameters (all distances in mm)
# ------------------------------------------------------------
R = 51.5
t = 3.6
s = 600.0
wavelength_mm = 540e-6
D = 22.86
n_samples = 10001

# SCHOTT N-BK7 Sellmeier coefficients.
B = np.array([1.03961212, 0.231792344, 1.01046945])
C = np.array([0.00600069867, 0.0200179144, 103.560653])

lam_um = 0.540
n = np.sqrt(
    1 + np.sum(B * lam_um**2 / (lam_um**2 - C))
)

# ------------------------------------------------------------
# Paraxial image plane, using the small-angle ray equations
# Coordinates z are measured from the front vertex.
# ------------------------------------------------------------
alpha_per_r = 1.0 / s
beta_per_r = (
    alpha_per_r - (n - 1.0) / R
) / n

gamma_per_r = n * beta_per_r
x_rear_per_r = 1.0 + t * beta_per_r

z_image = t - x_rear_per_r / gamma_per_r

# ------------------------------------------------------------
# Exact ray trace for a given entrance ray height
# Curved face faces the source; rear face is flat.
# ------------------------------------------------------------
def trace_ray(r):
    sag = R - np.sqrt(R**2 - r**2)

    # Incident ray angle relative to the optical axis
    alpha = np.arctan2(r, s + sag)

    # Surface-normal angle, with signed radial convention
    normal = -np.arcsin(r / R)

    # Refraction air -> glass
    theta_inside = normal + np.arcsin(
        np.sin(alpha - normal) / n
    )

    # Ray intersection with the planar rear surface
    x_rear = r + (t - sag) * np.tan(theta_inside)

    # Refraction glass -> air at the planar surface
    theta_out = np.arcsin(
        n * np.sin(theta_inside)
    )

    z_focus = t - x_rear / np.tan(theta_out)

    return sag, x_rear, theta_inside, z_focus


# ------------------------------------------------------------
# Trace rays from center to edge of modeled pupil
# ------------------------------------------------------------
rho = np.linspace(0.0, 1.0, n_samples)
r = rho * D / 2.0

sag = R - np.sqrt(R**2 - r**2)
alpha = np.arctan2(r, s + sag)
normal = -np.arcsin(r / R)

theta_inside = normal + np.arcsin(
    np.sin(alpha - normal) / n
)

x_rear = r + (t - sag) * np.tan(theta_inside)

# Optical path lengths
opl_object = np.sqrt((s + sag)**2 + r**2)

opl_glass = n * np.sqrt(
    (x_rear - r)**2 + (t - sag)**2
)

opl_output = np.sqrt(
    x_rear**2 + (z_image - t)**2
)

opl = opl_object + opl_glass + opl_output

# OPD relative to central ray, in waves
waves = (opl - opl[0]) / wavelength_mm

# ------------------------------------------------------------
# Fit orthonormal radial Zernike modes:
# piston, defocus Z20, primary spherical Z40
# Area-weighted fit for a uniformly weighted circular pupil
# ------------------------------------------------------------
Z20 = np.sqrt(3.0) * (2 * rho**2 - 1)
Z40 = np.sqrt(5.0) * (
    6 * rho**4 - 6 * rho**2 + 1
)

A = np.column_stack([
    np.ones_like(rho),
    Z20,
    Z40
])

weights = 2.0 * rho
sqrt_weights = np.sqrt(weights)

coefficients, *_ = np.linalg.lstsq(
    A * sqrt_weights[:, None],
    waves * sqrt_weights,
    rcond=None
)

piston, defocus_coeff, spherical_coeff = coefficients

# The first radius is r=0, so use a nonzero marginal ray.
_, _, _, z_marginal = trace_ray(D / 2.0)

print(f"N-BK7 index at 540 nm: {n:.8f}")
print(f"Paraxial image plane from front vertex: {z_image:.4f} mm")
print(f"Paraxial image plane from rear surface: {z_image - t:.4f} mm")
print(f"Marginal focus from rear surface: {z_marginal - t:.4f} mm")
print(f"Longitudinal spherical aberration: {z_image - z_marginal:.4f} mm")
print(f"Primary spherical Zernike coefficient: {spherical_coeff:.4f} waves RMS")
print(f"Primary spherical OPD RMS: {abs(spherical_coeff) * wavelength_mm * 1e6:.1f} nm")