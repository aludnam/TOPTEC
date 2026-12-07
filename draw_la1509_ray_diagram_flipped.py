"""Draw nominal ray trace for LA1509-A-ML with flipped orientation.

Curved surface faces the camera; flat surface faces the source.
Assumptions: 540 nm, N-BK7 Sellmeier index, object is 335 mm before
front (flat) surface, plano-convex lens R=51.5 mm, center thickness
3.6 mm, modeled pupil diameter 22.86 mm. Nominal ideal surfaces only.

Outputs PNG, SVG and PDF to /mnt/data.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

# Parameters (mm unless noted)
LAMBDA_UM = 0.540
R = 51.5
T = 3.6
OBJECT_DISTANCE = 335.  # measured from the front flat vertex
PUPIL_DIAMETER = 22.86
A = PUPIL_DIAMETER / 2

# SCHOTT N-BK7 Sellmeier coefficients
B = np.array([1.03961212, 0.231792344, 1.01046945])
C = np.array([0.00600069867, 0.0200179144, 103.560653])
n = np.sqrt(1.0 + np.sum(B * LAMBDA_UM**2 / (LAMBDA_UM**2 - C)))


def sag(y):
    return R - np.sqrt(R * R - y * y)


def trace_ray(y_entry):
    """Trace ray through flat entrance, glass, curved exit surface.

    x=0 is front flat surface; lens extends to x=T at curved vertex.
    Positive x points toward camera. y_entry is ray height at flat face.
    """
    # Source point is (-OBJECT_DISTANCE, 0), ray reaches flat face at (0,y_entry)
    alpha = np.arctan2(y_entry, OBJECT_DISTANCE)

    # Refraction at flat air->glass surface (normal angle = 0)
    theta_glass = np.arcsin(np.sin(alpha) / n)

    # Curved back surface is x = T - sag(y). Find ray/surface intersection.
    y_exit = y_entry + T * np.tan(theta_glass)
    for _ in range(30):
        x_exit = T - sag(y_exit)
        y_new = y_entry + x_exit * np.tan(theta_glass)
        if abs(y_new - y_exit) < 1e-12:
            y_exit = y_new
            break
        y_exit = y_new
    x_exit = T - sag(y_exit)

    # Normal at the curved exit surface, pointing generally toward +x
    normal_angle = np.arcsin(y_exit / R)

    # Snell: glass -> air, angle is relative to local surface normal
    incidence_rel = theta_glass - normal_angle
    refraction_rel = np.arcsin(n * np.sin(incidence_rel))
    theta_out = normal_angle + refraction_rel

    # Axis intercept of the outgoing ray
    if abs(np.tan(theta_out)) < 1e-15:
        x_focus = np.inf
    else:
        x_focus = x_exit - y_exit / np.tan(theta_out)

    return {
        "y_entry": y_entry,
        "alpha": alpha,
        "theta_glass": theta_glass,
        "y_exit": y_exit,
        "x_exit": x_exit,
        "normal_angle": normal_angle,
        "theta_out": theta_out,
        "x_focus": x_focus,
    }


# Trace near-axis and marginal ray
paraxial = trace_ray(1e-3)
x_para = paraxial["x_focus"]
edge = trace_ray(A)
x_marginal = edge["x_focus"]
sa_longitudinal = x_para - x_marginal

# Choose ray heights across the entrance aperture
heights_abs = np.array([1.5, 3.0, 4.5, 6.0, 7.5, 9.0, A])
colors = plt.cm.viridis(np.linspace(0.12, 0.9, len(heights_abs)))
traces = []
for h, c in zip(heights_abs, colors):
    for sign in (-1, 1):
        tr = trace_ray(sign * h)
        tr["color"] = c
        traces.append(tr)

# Lens profile: flat front x=0; curved exit x=T-sag(y)
ys = np.linspace(-A, A, 500)
x_curve = T - sag(ys)
lens_poly = np.vstack([
    np.column_stack([np.zeros_like(ys), ys]),
    np.column_stack([x_curve[::-1], ys[::-1]])
])

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.titlesize": 17,
})
fig = plt.figure(figsize=(15, 9), facecolor="white", constrained_layout=True)
gs = fig.add_gridspec(2, 1, height_ratios=[0.72, 1.5])

# Panel A: full setup
ax0 = fig.add_subplot(gs[0, 0])
ax0.set_title("A. Overall optical layout (vertical scale exaggerated; distances labeled)", loc="left", weight="bold")
ax0.set_xlim(-350, 150)
ax0.set_ylim(-17, 17)
ax0.axhline(0, color="0.35", lw=0.8, zorder=0)
ax0.add_patch(Polygon(lens_poly, closed=True, facecolor="#b9dff2", edgecolor="#28658a", lw=1.5, alpha=0.9, zorder=3))
ax0.plot([-OBJECT_DISTANCE], [0], marker="o", color="#a23b3b", ms=7, zorder=5)
ax0.annotate("10 µm pinhole\n(object plane)", xy=(-OBJECT_DISTANCE, 0), xytext=(-OBJECT_DISTANCE-10, 8),
             arrowprops=dict(arrowstyle="->", color="#a23b3b", lw=1.2), ha="left", va="bottom", color="#772b2b")
for tr in traces:
    y0 = tr["y_entry"]
    ye = tr["y_exit"]
    xe = tr["x_exit"]
    theta_g = tr["theta_glass"]
    theta_out = tr["theta_out"]
    c = tr["color"]
    # source -> flat entrance
    ax0.plot([-OBJECT_DISTANCE, 0], [0, y0], color=c, lw=1.05, alpha=0.9, zorder=2)
    # inside glass
    ax0.plot([0, xe], [y0, ye], color=c, lw=1.2, zorder=4)
    # exiting ray
    x_end = 150
    y_end = ye + np.tan(theta_out) * (x_end - xe)
    ax0.plot([xe, x_end], [ye, y_end], color=c, lw=1.05, alpha=0.9, zorder=2)

ax0.axvline(x_para, color="#222222", ls="--", lw=1.2)
ax0.axvline(x_marginal, color="#d95f02", ls=":", lw=1.4)
ax0.text(77, 14.5,
         f"Paraxial plane: {x_para:.2f} mm from front flat vertex\n"
         f"Edge-ray focus: {x_marginal:.2f} mm from front flat vertex",
         ha="left", va="top", fontsize=9,
         bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", alpha=0.95))
ax0.annotate("", xy=(0, -15), xytext=(-OBJECT_DISTANCE, -15),
             arrowprops=dict(arrowstyle="<->", lw=1.0, color="0.25"))
ax0.text(-OBJECT_DISTANCE / 2, -14.5, "{:} mm object distance".format(OBJECT_DISTANCE), ha="center", va="bottom", color="0.2")
ax0.set_xlabel("Axial coordinate x [mm] (front flat surface at x = 0)")
ax0.set_yticks([-10, 0, 10])
ax0.set_ylabel("Ray height [mm]")
ax0.grid(alpha=0.15)

# Panel B: magnified area around lens and image-side foci
ax1 = fig.add_subplot(gs[1, 0])
ax1.set_title("B. Magnified ray trace through the flipped lens", loc="left", weight="bold")
ax1.set_xlim(-32, 150)
ax1.set_ylim(-13.0, 13.0)
ax1.set_aspect("equal", adjustable="box")
ax1.axhline(0, color="0.35", lw=0.8, zorder=0)
ax1.add_patch(Polygon(lens_poly, closed=True, facecolor="#b9dff2", edgecolor="#28658a", lw=1.5, alpha=0.9, zorder=3))
for tr in traces:
    y0 = tr["y_entry"]
    ye = tr["y_exit"]
    xe = tr["x_exit"]
    theta_g = tr["theta_glass"]
    theta_out = tr["theta_out"]
    c = tr["color"]
    x0 = -32.0
    y0_plot = y0 * (x0 + OBJECT_DISTANCE) / OBJECT_DISTANCE
    ax1.plot([x0, 0], [y0_plot, y0], color=c, lw=1.15, zorder=2)
    ax1.plot([0, xe], [y0, ye], color=c, lw=1.35, zorder=4)
    xend = 150
    yend = ye + np.tan(theta_out) * (xend - xe)
    ax1.plot([xe, xend], [ye, yend], color=c, lw=1.15, zorder=2)

ax1.axvline(x_para, color="#222222", ls="--", lw=1.35,
            label=f"Paraxial focus: {x_para:.2f} mm from front vertex")
ax1.axvline(x_marginal, color="#d95f02", ls=":", lw=1.6,
            label=f"Edge-ray focus: {x_marginal:.2f} mm from front vertex")
ax1.annotate("Flat entrance face", xy=(0.05, 8.5), xytext=(-28, 6.2),
             arrowprops=dict(arrowstyle="->", color="#28658a", lw=1.1),
             ha="left", va="bottom", color="#204e6b", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax1.annotate("Curved exit face", xy=(T - sag(9.0), 9.0), xytext=(9.5, 10.5),
             arrowprops=dict(arrowstyle="->", color="#28658a", lw=1.1),
             ha="left", va="bottom", color="#204e6b", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax1.text(29, 12.3, "Incoming rays originate from the pinhole {:} mm to the left".format(OBJECT_DISTANCE), ha="left", va="top", color="0.3", fontsize=9)
ax1.text(51, -11.7, f"Longitudinal spherical aberration ≈ {sa_longitudinal:.2f} mm", ha="center", va="center",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", alpha=0.95))
ax1.set_xlabel("Axial coordinate x [mm] (front flat vertex = 0; center thickness = 3.6 mm)")
ax1.set_ylabel("Ray height [mm]")
ax1.grid(alpha=0.18)
ax1.legend(loc="upper right", framealpha=0.95, fontsize=9)

fig.suptitle("Ray diagram: 540 nm pinhole → flipped LA1509-A-ML → image plane", weight="bold")
fig.text(0.5, -0.005,
         f"Nominal model: N-BK7 n(540 nm)={n:.6f}; R=51.5 mm; center thickness=3.6 mm; modeled pupil Ø={PUPIL_DIAMETER:.2f} mm; flat surface faces source, curved surface faces camera. Not a measured lens prescription.",
         ha="center", va="bottom", fontsize=8.5, color="0.25")

savethis = 0
if savethis: 
    outdir = Path("./")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(outdir / f"LA1509_ray_diagram_flipped.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

print(f"N-BK7 index at {LAMBDA_UM*1000:.0f} nm: {n:.8f}")
print(f"Paraxial focus from front flat vertex: {x_para:.4f} mm")
print(f"Paraxial focus from rear curved vertex: {x_para-T:.4f} mm")
print(f"Edge-ray focus from front flat vertex: {x_marginal:.4f} mm")
print(f"Edge-ray focus from rear curved vertex: {x_marginal - T:.4f} mm")
print(f"Longitudinal spherical aberration (paraxial - marginal): {sa_longitudinal:.4f} mm")
print("Saved LA1509_ray_diagram_flipped.png, .svg, .pdf")
