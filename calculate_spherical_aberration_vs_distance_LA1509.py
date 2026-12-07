# -*- coding: utf-8 -*-
"""
LA1509-A-ML: primary spherical aberration versus pinhole-to-lens distance.

The original two ray-tracing configurations are retained:
  1. Curved surface toward pinhole
  2. Curved surface toward camera

All distances are in mm. Object vergence is reported in dioptres:
    V [D] = 1000 / object_distance [mm]
Infinity is represented by V = 0 D.

The script calculates the wavefront at each configuration's own paraxial
image plane and fits piston, Z20 defocus and Z40 primary spherical
aberration. The plotted signed Z40 coefficient is in wavelength RMS (orthonormal
Zernike convention). The horizontal axis is pinhole-to-lens distance.

The polynomial trend lines are empirical guides, not a universal law.
"""

import csv
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Lens and experiment parameters (all distances in mm)
# ============================================================
R = 51.5
t = 3.6
wavelength_mm = 540e-6
wavelength_nm = 540.0
D = 22.86
n_samples = 10001

# Enter any finite object distances (mm). Include np.inf to calculate
# the infinity-conjugate case directly using collimated input rays.
OBJECT_DISTANCES_MM = [205.0, 300.0, 340.0, 500.0, 750.0,
                       1000.0, 1500.0, 2000.0, np.inf]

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
A = np.column_stack([np.ones_like(rho), Z20, Z40])
weights = 2.0 * rho
sqrt_weights = np.sqrt(weights)


def fit_zernikes(opl, z_image, label):
    """Fit OPD in waves; return signed and absolute Z40 coefficients."""
    waves = (opl - opl[0]) / wavelength_mm

    coeff, *_ = np.linalg.lstsq(
        A * sqrt_weights[:, None],
        waves * sqrt_weights,
        rcond=None
    )
    piston, defocus, spherical = coeff

    spherical_rms_waves = abs(spherical)
    spherical_rms_nm = spherical_rms_waves * wavelength_nm
    signed_spherical_nm = spherical * wavelength_nm

    residual = waves - (piston + defocus * Z20 + spherical * Z40)
    residual_rms = np.sqrt(
        np.sum(weights * residual**2) / np.sum(weights)
    )

    return {
        "z_image_mm": z_image,
        "defocus_waves": defocus,
        "spherical_z40_waves": spherical,
        "spherical_z40_signed_nm": signed_spherical_nm,
        "spherical_rms_waves": spherical_rms_waves,
        "spherical_rms_nm": spherical_rms_nm,
        "residual_rms_waves": residual_rms,
    }


# ============================================================
# Configuration 1:
# Curved surface toward pinhole
# Light enters curved surface and exits flat surface
# ============================================================
def curved_toward_pinhole(s_obj):
    r = rho * D / 2.0
    sag = R - np.sqrt(R**2 - r**2)

    # Incident ray angle; for infinity, rays are parallel to the axis.
    if np.isinf(s_obj):
        alpha = np.zeros_like(r)
        # For a plane wave, the path from a fixed reference plane to
        # the curved entrance surface differs by the surface sag.
        opl_object = sag
    else:
        alpha = np.arctan2(r, s_obj + sag)
        opl_object = np.sqrt((s_obj + sag)**2 + r**2)

    normal = -np.arcsin(r / R)

    # Refraction air -> glass
    theta_inside = normal + np.arcsin(
        np.sin(alpha - normal) / n
    )

    # Intersection with flat rear surface
    x_rear = r + (t - sag) * np.tan(theta_inside)

    # Paraxial image plane
    alpha_per_r = 0.0 if np.isinf(s_obj) else 1.0 / s_obj
    beta_per_r = (alpha_per_r - (n - 1.0) / R) / n
    gamma_per_r = n * beta_per_r
    x_rear_per_r = 1.0 + t * beta_per_r
    z_image = t - x_rear_per_r / gamma_per_r

    # Optical path lengths
    opl_glass = n * np.sqrt(
        (x_rear - r)**2 + (t - sag)**2
    )
    opl_output = np.sqrt(
        x_rear**2 + (z_image - t)**2
    )
    opl = opl_object + opl_glass + opl_output

    theta_out = np.arcsin(n * np.sin(theta_inside))
    z_focus_marginal = t - x_rear[-1] / np.tan(theta_out[-1])

    return z_image, z_focus_marginal, opl


# ============================================================
# Configuration 2:
# Curved surface toward camera
# Light enters flat surface and exits curved surface
# ============================================================
def curved_toward_camera(s_obj):
    r = rho * D / 2.0

    # Entrance surface is flat.
    alpha = np.zeros_like(r) if np.isinf(s_obj) else np.arctan2(r, s_obj)
    theta_inside = np.arcsin(np.sin(alpha) / n)

    # Find intersection with curved exit surface using Newton iteration.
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

    normal = np.arcsin(r_surface / R)

    # Refraction glass -> air
    theta_out = normal + np.arcsin(
        n * np.sin(theta_inside - normal)
    )

    # Paraxial image plane from the front flat vertex
    alpha_per_r = 0.0 if np.isinf(s_obj) else 1.0 / s_obj
    beta_per_r = alpha_per_r / n
    r_surface_per_r = 1.0 + t * beta_per_r
    theta_out_per_r = (
        n * beta_per_r
        - (n - 1.0) * r_surface_per_r / R
    )
    z_image = t - r_surface_per_r / theta_out_per_r

    # Optical path lengths
    if np.isinf(s_obj):
        opl_object = np.zeros_like(r)
    else:
        opl_object = np.sqrt(s_obj**2 + r**2)

    opl_glass = n * np.sqrt(
        (r_surface - r)**2 + z_surface**2
    )
    opl_output = np.sqrt(
        r_surface**2 + (z_image - z_surface)**2
    )
    opl = opl_object + opl_glass + opl_output

    z_focus_marginal = (
        z_surface[-1] - r_surface[-1] / np.tan(theta_out[-1])
    )
    return z_image, z_focus_marginal, opl


# ============================================================
# Sweep object distances
# ============================================================
CONFIGURATIONS = {
    "Curved toward pinhole": curved_toward_pinhole,
    "Curved toward camera": curved_toward_camera,
}

results = {name: [] for name in CONFIGURATIONS}

print("=" * 78)
print("LA1509-A-ML: PRIMARY SPHERICAL ABERRATION VS OBJECT VERGENCE")
print("=" * 78)
print(f"N-BK7 refractive index at {wavelength_nm:.1f} nm: {n:.9f}")
print(f"Pupil diameter: {D:.2f} mm | Wavelength: {wavelength_nm:.1f} nm")
print("\nAll Z40 coefficients use orthonormal Zernikes; signed values are shown.")
print("Vergence V = 1000 / s(mm), so infinity corresponds to 0 D.")

for s_obj in OBJECT_DISTANCES_MM:
    vergence = 0.0 if np.isinf(s_obj) else 1000.0 / s_obj
    distance_label = "Infinity" if np.isinf(s_obj) else f"{s_obj:.1f} mm"
    print(f"\nObject distance: {distance_label:>12s} | Vergence: {vergence:8.4f} D")

    for name, raytrace_function in CONFIGURATIONS.items():
        z_image, z_marginal, opl = raytrace_function(s_obj)
        fit = fit_zernikes(opl, z_image, name)
        fit.update({
            "configuration": name,
            "object_distance_mm": s_obj,
            "object_vergence_D": vergence,
            "longitudinal_spherical_aberration_mm": z_image - z_marginal,
        })
        results[name].append(fit)

        print(
            f"  {name:24s}: Z40 = "
            f"{fit['spherical_z40_signed_nm']:+.3f} nm RMS; "
            f"|SA| = {fit['spherical_rms_nm']:.3f} nm RMS; "
            f"LSA = {fit['longitudinal_spherical_aberration_mm']:+.6f} mm"
        )

# ============================================================
# Plot signed Z40 coefficient versus pinhole-to-lens distance
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)

for ax, (name, rows) in zip(axes, results.items()):
    # Infinity cannot be represented as a finite x coordinate. Plot all
    # finite-distance samples against distance, and show the direct infinity
    # result as a horizontal reference line with its value in the legend.
    finite_rows = [row for row in rows if np.isfinite(row["object_distance_mm"])]
    finite_rows.sort(key=lambda row: row["object_distance_mm"])
    x_dist = np.array([row["object_distance_mm"] for row in finite_rows])
    y_dist = np.array([row["spherical_z40_waves"] for row in finite_rows])

    ax.plot(x_dist, y_dist, "o-", linewidth=1.8, markersize=6,
            label="Finite-distance ray trace")
    ax.set_title(name)
    ax.set_xlabel("Pinhole-to-lens distance (mm)")
    ax.set_ylabel(r"Signed primary spherical $Z_4^0$ ($\lambda$ RMS)")
    ax.grid(True, alpha=0.3)

    # The empirical fits are still performed against object vergence,
    # because that is the variable used for the zero-vergence extrapolation.
    xf = np.array([row["object_vergence_D"] for row in finite_rows])
    yf = y_dist
    if len(xf) >= 2:
        degree = 1 if len(xf) == 2 else 2
        coeff = np.polyfit(xf, yf, degree)
        # Display the fitted relationship mapped back onto distance.
        xfit_dist = np.linspace(np.min(x_dist), np.max(x_dist), 300)
        xfit_vergence = 1000.0 / xfit_dist
        yfit = np.polyval(coeff, xfit_vergence)
        intercept = np.polyval(coeff, 0.0)
        ax.plot(xfit_dist, yfit, "--", linewidth=1.5,
                label=f"Degree-{degree} fit (∞ limit {intercept:+.4f} λ)")

    # Direct infinity ray trace is shown as a horizontal reference, rather
    # than falsely placing infinity at an arbitrary finite distance.
    infinity_rows = [row for row in rows if np.isinf(row["object_distance_mm"])]
    if infinity_rows:
        infinity_value = infinity_rows[0]["spherical_z40_waves"]
        ax.axhline(infinity_value, color="0.35", linestyle=":", linewidth=1.5,
                   label=f"Direct infinity result: {infinity_value:+.4f} λ")

    ax.legend(fontsize=8)

fig.suptitle(
    f"LA1509-A-ML spherical aberration vs pinhole-to-lens distance "
    f"({wavelength_nm:.0f} nm, pupil {D:.2f} mm)",
    fontsize=12
)
fig.tight_layout()
plot_filename = "LA1509_spherical_aberration_vs_distance.png"
fig.savefig(plot_filename, dpi=220, bbox_inches="tight")
print(f"\nSaved plot: {plot_filename}")

# Report empirical zero-vergence extrapolations from finite-distance points.
print("\\n" + "=" * 78)
print("ZERO-VERGENCE EXTRAPOLATION (FINITE-DISTANCE DATA ONLY)")
print("=" * 78)
for name, rows in results.items():
    finite_rows = [row for row in rows if np.isfinite(row["object_distance_mm"])]
    xv = np.array([row["object_vergence_D"] for row in finite_rows])
    yv = np.array([row["spherical_z40_waves"] for row in finite_rows])
    print(f"\\n{name}:")
    for degree in (1, 2):
        if len(xv) >= degree + 1:
            pfit = np.polyfit(xv, yv, degree)
            print(f"  Degree-{degree} extrapolated Z40 at 0 D: "
                  f"{np.polyval(pfit, 0.0):+.6f} λ RMS")
    infinity_rows = [row for row in rows if np.isinf(row["object_distance_mm"])]
    if infinity_rows:
        print(f"  Direct infinity ray-trace Z40:          "
              f"{infinity_rows[0]['spherical_z40_waves']:+.6f} λ RMS")

# ============================================================
# Save numerical results to CSV
# ============================================================
csv_filename = "LA1509_spherical_aberration_vs_vergence.csv"
fieldnames = [
    "configuration",
    "object_distance_mm",
    "object_vergence_D",
    "z_image_mm",
    "defocus_waves",
    "spherical_z40_waves",
    "spherical_z40_signed_nm",
    "spherical_rms_waves",
    "spherical_rms_nm",
    "residual_rms_waves",
    "longitudinal_spherical_aberration_mm",
]
with open(csv_filename, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for rows in results.values():
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})

print(f"Saved data: {csv_filename}")
plt.show()
