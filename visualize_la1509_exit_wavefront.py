#!/usr/bin/env python3
"""Visualize the wavefront just after a nominal Thorlabs LA1509-A-ML lens.

The script geometrically ray-traces an on-axis point source through the two
nominal refracting surfaces, computes optical path length (OPL), then maps the
wavefront onto a common plane just beyond the rear lens vertex.

Outputs:
  * wavefront radial profiles in waves
  * 2-D wavefront-error maps
  * a wrapped phase map
  * CSV ray data for inspection

Dependencies: numpy, matplotlib
"""
from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt

# Nominal lens geometry (mm)
RADIUS_MM = 51.5
CENTER_THICKNESS_MM = 3.6
OBJECT_DISTANCE_MM = 600.0
WAVELENGTH_NM = 540.0
# N-BK7 Sellmeier coefficients, wavelength in micrometres
SELLMEIER_B = np.array([1.03961212, 0.231792344, 1.01046945])
SELLMEIER_C = np.array([0.00600069867, 0.0200179144, 103.560653])


def n_nbk7(wavelength_nm: float) -> float:
    lam_um = wavelength_nm / 1000.0
    n2 = 1.0 + np.sum(
        SELLMEIER_B * lam_um**2 / (lam_um**2 - SELLMEIER_C)
    )
    return float(np.sqrt(n2))


def unit(v):
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("Cannot normalize a zero vector")
    return v / norm


def refract(d_in, normal, n1, n2):
    """Vector Snell law in 2-D coordinates [x,z].

    The normal is automatically oriented against the incident ray.
    Returns (direction, valid); valid=False indicates total internal reflection.
    """
    d = unit(d_in)
    N = unit(normal)
    if np.dot(d, N) > 0:
        N = -N
    cos_i = -np.dot(N, d)
    eta = n1 / n2
    k = 1.0 - eta**2 * (1.0 - cos_i**2)
    if k < 0:
        return None, False
    out = eta * d + (eta * cos_i - np.sqrt(max(k, 0.0))) * N
    return unit(out), True


def sag(r, R):
    return R - np.sqrt(np.maximum(R**2 - np.asarray(r)**2, 0.0))


def ray_trace_one(h, orientation, n_glass, aperture_radius, z_ref):
    """Trace a ray launched from on-axis object through lens.

    h is ray height at the first (source-side) surface, in mm.
    orientation: 'curved_to_source' or 'curved_to_camera'.
    Returns dict with ray geometry and OPL at a common exit plane.
    """
    R = RADIUS_MM
    T = CENTER_THICKNESS_MM
    source = np.array([0.0, -OBJECT_DISTANCE_MM])

    if orientation == "curved_to_source":
        # First surface: spherical cap, vertex z=0, sphere centre z=R.
        z1 = float(sag(h, R))
        p1 = np.array([h, z1])
        C1 = np.array([0.0, R])
        normal1 = p1 - C1
        normal1 = unit(normal1)
    else:
        # First surface is planar at z=0.
        p1 = np.array([h, 0.0])
        normal1 = np.array([0.0, -1.0])

    d_in = unit(p1 - source)
    d_glass, ok = refract(d_in, normal1, 1.0, n_glass)
    if not ok:
        return None

    # Intersect the refracted ray with the exit surface.
    if orientation == "curved_to_source":
        # Exit face is planar at z=T.
        if d_glass[1] <= 0:
            return None
        distance_glass = (T - p1[1]) / d_glass[1]
        if distance_glass <= 0:
            return None
        p2 = p1 + distance_glass * d_glass
        normal2 = np.array([0.0, 1.0])
    else:
        # Exit face is spherical, circle centre at z=T-R; use the camera-side cap.
        C2 = np.array([0.0, T - R])
        v = p1 - C2
        b = np.dot(v, d_glass)
        c = np.dot(v, v) - R**2
        disc = b*b - c  # d_glass is unit length
        if disc < 0:
            return None
        root = np.sqrt(disc)
        roots = [-b - root, -b + root]
        candidates = []
        for dist in roots:
            if dist > 0:
                pp = p1 + dist * d_glass
                if pp[1] >= C2[1] and abs(pp[0]) <= R:
                    candidates.append((dist, pp))
        if not candidates:
            return None
        distance_glass, p2 = min(candidates, key=lambda item: item[0])
        normal2 = unit(p2 - C2)

    # Apply the actual clear-aperture limit at both surface intersections.
    if abs(p1[0]) > aperture_radius or abs(p2[0]) > aperture_radius:
        return None

    d_out, ok = refract(d_glass, normal2, n_glass, 1.0)
    if not ok or d_out[1] <= 0:
        return None

    # Ray intersection with a common plane just after the rear vertex.
    distance_air = (z_ref - p2[1]) / d_out[1]
    if distance_air < -1e-9:
        return None
    distance_air = max(distance_air, 0.0)
    q = p2 + distance_air * d_out

    # Optical path length to the common reference plane.
    distance_object = np.linalg.norm(p1 - source)
    opl = distance_object + n_glass * distance_glass + distance_air

    # Ray intercept on the axis (used to estimate paraxial focus).
    if abs(d_out[0]) > 1e-12:
        z_axis = p2[1] - p2[0] * d_out[1] / d_out[0]
    else:
        z_axis = np.nan

    return {
        "h": h,
        "p1x": p1[0], "p1z": p1[1],
        "p2x": p2[0], "p2z": p2[1],
        "out_x": d_out[0], "out_z": d_out[1],
        "x_ref": q[0], "z_ref": q[1],
        "opl": opl,
        "z_axis": z_axis,
    }


def weighted_fit_piston_defocus(rho, opd_waves):
    """Fit piston + quadratic defocus term using area-like radial weights."""
    weights = np.maximum(rho, 1e-8)
    A = np.column_stack([np.ones_like(rho), rho**2])
    Aw = A * np.sqrt(weights)[:, None]
    bw = opd_waves * np.sqrt(weights)
    coeff, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
    return A @ coeff, coeff


def make_plots(rows, orientation, output_dir, wavelength_nm):
    # Sort radial samples by mapped coordinate and collapse tiny duplicate values.
    rows = sorted(rows, key=lambda r: abs(r["x_ref"]))
    radius = np.array([abs(r["x_ref"]) for r in rows])
    opl = np.array([r["opl"] for r in rows])

    unique_radius, inverse = np.unique(np.round(radius, 10), return_inverse=True)
    if len(unique_radius) < 20:
        raise RuntimeError("Too few rays survived the aperture; increase N_RAYS or check dimensions.")
    opl_u = np.zeros_like(unique_radius)
    count = np.zeros_like(unique_radius)
    np.add.at(opl_u, inverse, opl)
    np.add.at(count, inverse, 1)
    opl_u /= count

    # Find paraxial focus from intercepts of near-axis rays: z_axis ~= z0 + c*r^2.
    hvals = np.array([r["h"] for r in rows])
    zaxis = np.array([r["z_axis"] for r in rows])
    ok = np.isfinite(zaxis) & (np.abs(hvals) > 1e-6) & (hvals <= 0.8)
    if np.count_nonzero(ok) >= 6:
        cfit = np.polyfit(hvals[ok]**2, zaxis[ok], 1)
        z_focus = float(cfit[-1])
    else:
        # fallback: smallest-height non-central rays
        ok = np.isfinite(zaxis) & (np.abs(hvals) > 1e-6)
        idx = np.argsort(hvals[ok])[:max(3, min(8, np.count_nonzero(ok)))]
        z_focus = float(np.median(zaxis[ok][idx]))

    z_ref = float(np.median([r["z_ref"] for r in rows]))
    distance_to_focus = np.sqrt(unique_radius**2 + (z_focus - z_ref)**2)
    total_to_focus = opl_u + distance_to_focus
    opd_mm = total_to_focus - total_to_focus[0]
    wavelength_mm = wavelength_nm * 1e-6
    opd_waves = opd_mm / wavelength_mm

    rho = unique_radius / unique_radius.max()
    fitted_low_order, coeff = weighted_fit_piston_defocus(rho, opd_waves)
    residual = opd_waves - fitted_low_order

    # Also retain the actual phase at the common exit plane, relative to
    # the axial ray. This contains the converging spherical curvature plus
    # the lens aberration; it is not just an aberration residual.
    phase_waves = (opl_u - opl_u[0]) / wavelength_mm

    # Plot radial profiles.
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.7), constrained_layout=True)
    ax[0].plot(unique_radius, phase_waves, lw=1.7)
    ax[0].set_title("OPL phase at exit plane (unwrapped)")
    ax[0].set_xlabel("Radius on common exit plane [mm]")
    ax[0].set_ylabel("Relative phase [waves]")
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(unique_radius, opd_waves, lw=2)
    ax[1].set_title("OPD vs ideal paraxial reference sphere")
    ax[1].set_xlabel("Radius on common exit plane [mm]")
    ax[1].set_ylabel("OPD [waves at %.0f nm]" % wavelength_nm)
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(rho, residual, color="tab:red", lw=2)
    ax[2].set_title("Residual after removing piston + defocus")
    ax[2].set_xlabel("Normalized exit-pupil radius ρ")
    ax[2].set_ylabel("Residual OPD [waves]")
    ax[2].grid(True, alpha=0.3)
    fig.suptitle(f"LA1509-A-ML exit wavefront — {orientation.replace('_', ' ')}")
    fig.savefig(output_dir / "wavefront_radial_profiles.png", dpi=180)
    fig.savefig(output_dir / "wavefront_radial_profiles.pdf")
    plt.close(fig)

    # Build 2D radial maps for the real wrapped phase and aberration residual.
    extent = unique_radius.max()
    nmap = 501
    xx = np.linspace(-extent, extent, nmap)
    XX, YY = np.meshgrid(xx, xx)
    RR = np.sqrt(XX**2 + YY**2)
    rho_map = RR / extent
    map_resid = np.interp(rho_map.ravel(), rho, residual).reshape(RR.shape)
    map_phase_waves = np.interp(
        rho_map.ravel(), rho, phase_waves
    ).reshape(RR.shape)
    map_resid[RR > extent] = np.nan
    map_phase_waves[RR > extent] = np.nan

    wrapped_actual = np.angle(np.exp(1j * 2*np.pi * map_phase_waves))
    wrapped_residual = np.angle(np.exp(1j * 2*np.pi * map_resid))

    fig, ax = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    im0 = ax[0].imshow(wrapped_actual, extent=[-extent, extent, -extent, extent],
                       origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi, aspect="equal")
    ax[0].set_title("Actual wrapped phase just after lens")
    ax[0].set_xlabel("x [mm]")
    ax[0].set_ylabel("y [mm]")
    fig.colorbar(im0, ax=ax[0], label="Phase [rad]")

    im1 = ax[1].imshow(map_resid, extent=[-extent, extent, -extent, extent],
                       origin="lower", cmap="RdBu_r", aspect="equal")
    ax[1].set_title("OPD error after piston/defocus removal")
    ax[1].set_xlabel("x [mm]")
    ax[1].set_ylabel("y [mm]")
    fig.colorbar(im1, ax=ax[1], label="OPD [waves]")

    im2 = ax[2].imshow(wrapped_residual, extent=[-extent, extent, -extent, extent],
                       origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi, aspect="equal")
    ax[2].set_title("Wrapped aberration residual phase")
    ax[2].set_xlabel("x [mm]")
    ax[2].set_ylabel("y [mm]")
    fig.colorbar(im2, ax=ax[2], label="Phase [rad]")
    fig.suptitle(f"Exit wavefront maps — paraxial focus ≈ {z_focus - CENTER_THICKNESS_MM:.3f} mm from rear vertex")
    fig.savefig(output_dir / "wavefront_2d_maps.png", dpi=180)
    fig.savefig(output_dir / "wavefront_2d_maps.pdf")
    plt.close(fig)

    # Save ray-level wavefront data for analysis.
    with (output_dir / "wavefront_radial_data.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["radius_on_exit_plane_mm", "opl_to_reference_plane_mm",
                         "opd_vs_paraxial_sphere_waves", "residual_after_piston_defocus_waves"])
        for vals in zip(unique_radius, opl_u, opd_waves, residual):
            writer.writerow(vals)

    return z_focus, coeff, float(np.sqrt(np.average(residual**2, weights=np.maximum(rho, 1e-8))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orientation", choices=["curved_to_source", "curved_to_camera"],
                        default="curved_to_source", help="Which side of lens faces the pinhole")
    parser.add_argument("--pupil-diameter-mm", type=float, default=22.86,
                        help="Effective circular aperture/pupil diameter in mm")
    parser.add_argument("--n-rays", type=int, default=1601,
                        help="Number of meridional rays (odd recommended)")
    parser.add_argument("--wavelength-nm", type=float, default=WAVELENGTH_NM)
    parser.add_argument("--out", type=Path, default=Path("la1509_wavefront_output"))
    args = parser.parse_args()

    if args.pupil_diameter_mm <= 0 or args.pupil_diameter_mm >= 2*RADIUS_MM:
        raise ValueError("Pupil diameter must be positive and less than lens curvature diameter (103 mm).")
    if args.n_rays < 101:
        raise ValueError("Use at least 101 rays for a useful wavefront profile.")

    args.out.mkdir(parents=True, exist_ok=True)
    n_glass = n_nbk7(args.wavelength_nm)
    radius = args.pupil_diameter_mm / 2.0
    # Keep launch rays slightly inside the physical aperture edge to avoid tangent surface cases.
    heights = np.linspace(0.0, radius * (1.0 - 1e-8), args.n_rays)
    # Common plane just beyond the rear vertex.
    z_ref = CENTER_THICKNESS_MM + 0.05

    ray_rows = []
    for h in heights:
        row = ray_trace_one(float(h), args.orientation, n_glass, radius, z_ref)
        if row is not None:
            ray_rows.append(row)

    if len(ray_rows) < 50:
        raise RuntimeError(
            f"Only {len(ray_rows)} rays passed through the lens. "
            "Try a smaller pupil or check the orientation."
        )

    # Save traced ray geometry.
    with (args.out / "ray_trace.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ray_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ray_rows)

    z_focus, coeff, residual_rms = make_plots(
        ray_rows, args.orientation, args.out, args.wavelength_nm
    )

    print(f"N-BK7 index at {args.wavelength_nm:.1f} nm: {n_glass:.8f}")
    print(f"Orientation: {args.orientation}")
    print(f"Requested aperture: {args.pupil_diameter_mm:.3f} mm")
    print(f"Rays transmitted: {len(ray_rows)} / {len(heights)}")
    print(f"Paraxial focus from front vertex: {z_focus:.4f} mm")
    print(f"Paraxial focus from rear vertex: {z_focus-CENTER_THICKNESS_MM:.4f} mm")
    print(f"Fit to OPD [waves]: piston={coeff[0]:.6g}, defocus-like={coeff[1]:.6g}")
    print(f"Residual RMS after removing piston+defocus: {residual_rms:.5f} waves")
    print(f"Files saved to: {args.out.resolve()}")


if __name__ == "__main__":
    main()
