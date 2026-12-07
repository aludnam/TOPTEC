"""Draw the nominal on-axis ray trace for a Thorlabs LA1509-A-ML.

Assumptions: 540 nm, N-BK7 Sellmeier index, object distance 340 mm from
front vertex, curved surface facing the source, plano rear surface, R=51.5 mm,
center thickness=3.6 mm, modeled clear pupil diameter=22.86 mm.

Outputs PNG, SVG and PDF next to this script.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from pathlib import Path

# ---------------- Parameters (mm unless noted) ----------------
LAMBDA_UM = 0.540
R = 51.5
T = 3.6
OBJECT_DISTANCE = 340.0
PUPIL_DIAMETER = 22.86
A = PUPIL_DIAMETER / 2

# SCHOTT N-BK7 Sellmeier equation at 0.540 um
B = np.array([1.03961212, 0.231792344, 1.01046945])
C = np.array([0.00600069867, 0.0200179144, 103.560653])
n = np.sqrt(1.0 + np.sum(B * LAMBDA_UM**2 / (LAMBDA_UM**2 - C)))

# ---------------- Exact meridional refraction trace ----------------
def trace_ray(y_hit):
    """Trace an on-axis object ray that reaches first surface at height y_hit.

    x=0 is the curved-surface vertex; positive x points toward the camera.
    Returns surface and propagation coordinates in mm/radians.
    """
    sag = R - np.sqrt(R**2 - y_hit**2)
    # Ray from source (-OBJECT_DISTANCE, 0) to (sag, y_hit)
    alpha = np.arctan2(y_hit, OBJECT_DISTANCE + sag)
    # Surface normal angle pointing into the center of curvature
    normal = -np.arcsin(y_hit / R)
    # Air -> glass
    delta_in = alpha - normal
    theta_glass = normal + np.arcsin(np.sin(delta_in) / n)
    # Propagate to the flat rear surface x=T
    y_rear = y_hit + (T - sag) * np.tan(theta_glass)
    # Glass -> air at the flat surface (normal angle is zero)
    arg = n * np.sin(theta_glass)
    if abs(arg) >= 1:
        raise ValueError("Total internal reflection encountered in ray trace")
    theta_out = np.arcsin(arg)
    # Intersect outgoing ray with axis y=0; x is measured from front vertex
    x_focus = T - y_rear / np.tan(theta_out)
    return {
        "y_hit": y_hit,
        "sag": sag,
        "alpha": alpha,
        "theta_glass": theta_glass,
        "y_rear": y_rear,
        "theta_out": theta_out,
        "x_focus": x_focus,
    }

# Use a very small non-zero ray height for the paraxial focus estimate
paraxial = trace_ray(1e-4)
x_para = paraxial["x_focus"]
edge = trace_ray(A)
x_marginal = edge["x_focus"]
sa_longitudinal = x_para - x_marginal

# Rays at multiple pupil heights on both sides of the axis
heights_abs = np.array([1.5, 3.0, 4.5, 6.0, 7.5, 9.0, A])
colors = plt.cm.viridis(np.linspace(0.12, 0.9, len(heights_abs)))
traces = []
for h, c in zip(heights_abs, colors):
    for sign in (-1, 1):
        tr = trace_ray(sign * h)
        tr["color"] = c
        traces.append(tr)

# Lens profile for drawing
ys = np.linspace(-A, A, 500)
sags = R - np.sqrt(R**2 - ys**2)
lens_poly = np.vstack([
    np.column_stack([sags, ys]),
    np.column_stack([np.full_like(ys, T), ys[::-1]])
])

# ---------------- Plot ----------------
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.titlesize": 17,
})
fig = plt.figure(figsize=(15, 9), facecolor="white", constrained_layout=True)
gs = fig.add_gridspec(2, 1, height_ratios=[0.72, 1.5])

# ---- Panel A: full setup schematic ----
ax0 = fig.add_subplot(gs[0, 0])
ax0.set_title("A. Overall optical layout (vertical scale exaggerated; distances labeled)", loc="left", weight="bold")
ax0.set_xlim(-OBJECT_DISTANCE-15, 150)
ax0.set_ylim(-17, 17)
ax0.axhline(0, color="0.35", lw=0.8, ls="-", zorder=0)

# Lens shape
ax0.add_patch(Polygon(lens_poly, closed=True, facecolor="#b9dff2", edgecolor="#28658a", lw=1.5, alpha=0.9, zorder=3))
# Pinhole source
ax0.plot([-OBJECT_DISTANCE], [0], marker="o", color="#a23b3b", ms=7, zorder=5)
ax0.annotate("10 µm pinhole\n(object plane)", xy=(-OBJECT_DISTANCE, 0), xytext=(-OBJECT_DISTANCE, 8),
             arrowprops=dict(arrowstyle="->", color="#a23b3b", lw=1.2), ha="left", va="bottom", color="#772b2b")
# Ray fans, full segment from source through lens to image-side span
for tr in traces:
    yh = tr["y_hit"]
    sag = tr["sag"]
    yrear = tr["y_rear"]
    theta_out = tr["theta_out"]
    xfocus = tr["x_focus"]
    # source to curved surface
    ax0.plot([-OBJECT_DISTANCE, sag], [0, yh], color=tr["color"], lw=1.05, alpha=0.9, zorder=2)
    # inside glass
    ax0.plot([sag, T], [yh, yrear], color=tr["color"], lw=1.2, zorder=4)
    # outgoing ray to right-hand display limit
    x_end = 140
    y_end = yrear + np.tan(theta_out) * (x_end - T)
    ax0.plot([T, x_end], [yrear, y_end], color=tr["color"], lw=1.05, alpha=0.9, zorder=2)

# Focus and reference plane markers
ax0.axvline(x_para, color="#222222", ls="--", lw=1.2)
ax0.axvline(x_marginal, color="#d95f02", ls=":", lw=1.4)
# The two focal positions are only 2.5 mm apart, so label them in a
# single callout rather than placing overlapping arrows on the overview.
ax0.text(78, 14.5,
         f"Paraxial plane: {x_para:.2f} mm from front vertex\n"
         f"Edge-ray focus: {x_marginal:.2f} mm from front vertex",
         ha="left", va="top", fontsize=9,
         bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", alpha=0.95))
# Distance arrows
ax0.annotate("", xy=(0, -15), xytext=(-OBJECT_DISTANCE, -15),
             arrowprops=dict(arrowstyle="<->", lw=1.0, color="0.25"))
ax0.text(-OBJECT_DISTANCE/2, -14.5, "{:} mm object distance".format(OBJECT_DISTANCE), ha="center", va="bottom", color="0.2")
ax0.set_xlabel("Axial coordinate x [mm] (curved-surface vertex at x = 0)")
ax0.set_yticks([-10, 0, 10])
ax0.set_ylabel("Ray height [mm]")
ax0.grid(alpha=0.15)

# ---- Panel B: magnified optical path around lens and image plane ----
ax1 = fig.add_subplot(gs[1, 0])
ax1.set_title("B. Magnified ray trace through the actual nominal lens surfaces", loc="left", weight="bold")
ax1.set_xlim(-32, 150)
ax1.set_ylim(-13.0, 13.0)
# ax1.set_ylim(-5.0, 5.0)
# ax1.set_xlim(100, 127)
ax1.set_aspect("equal", adjustable="box")
ax1.axhline(0, color="0.35", lw=0.8, zorder=0)
ax1.add_patch(Polygon(lens_poly, closed=True, facecolor="#b9dff2", edgecolor="#28658a", lw=1.5, alpha=0.9, zorder=3))

for tr in traces:
    yh = tr["y_hit"]
    sag = tr["sag"]
    yrear = tr["y_rear"]
    theta_out = tr["theta_out"]
    # Start the incoming ray at x=-32, on its geometric line from the source
    x0 = -32.0
    y0 = yh * (x0 + OBJECT_DISTANCE) / (OBJECT_DISTANCE + sag)
    ax1.plot([x0, sag], [y0, yh], color=tr["color"], lw=1.15, zorder=2)
    ax1.plot([sag, T], [yh, yrear], color=tr["color"], lw=1.35, zorder=4)
    # Direction arrows along outgoing rays
    xend = 160
    yend = yrear + np.tan(theta_out) * (xend - T)
    ax1.plot([T, xend], [yrear, yend], color=tr["color"], lw=1.15, zorder=2)

# Highlight paraxial and marginal axial focus references
ax1.axvline(x_para, color="#222222", ls="--", lw=1.35, label=f"Paraxial focus: {x_para:.2f} mm from front vertex")
ax1.axvline(x_marginal, color="#d95f02", ls=":", lw=1.6, label=f"Edge-ray focus: {x_marginal:.2f} mm from front vertex")
ax1.annotate("Curved entrance face", xy=(0.15, 8.4), xytext=(-26, 5.8),
             arrowprops=dict(arrowstyle="->", color="#28658a", lw=1.1),
             ha="left", va="bottom", color="#204e6b", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax1.annotate("Flat rear face", xy=(T, -8.8), xytext=(8.5, -7.4),
             arrowprops=dict(arrowstyle="->", color="#28658a", lw=1.1),
             ha="left", va="center", color="#204e6b", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
ax1.text(27, 12.3, "Incoming rays originate from the pinhole {:} mm to the left".format(OBJECT_DISTANCE), ha="left", va="top", color="0.3", fontsize=9)
ax1.text(52, -11.7, f"Longitudinal spherical aberration ≈ {sa_longitudinal:.2f} mm", ha="center", va="center",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", alpha=0.95))
ax1.set_xlabel("Axial coordinate x [mm] (front curved vertex = 0; rear plane = 3.6 mm)")
ax1.set_ylabel("Ray height [mm]")
ax1.grid(alpha=0.18)
ax1.legend(loc="upper right", framealpha=0.95, fontsize=9)

fig.suptitle("Ray diagram: 540 nm pinhole source → Thorlabs LA1509-A-ML → image plane", weight="bold")
fig.text(0.5, -0.005,
         f"Nominal model: N-BK7 n(540 nm)={n:.6f}; R=51.5 mm; center thickness=3.6 mm; modeled pupil Ø={PUPIL_DIAMETER:.2f} mm; curved surface faces source. Not a measured lens prescription.",
         ha="center", va="bottom", fontsize=8.5, color="0.25")

savethis = 1
if savethis: 
    outdir = Path("./")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(outdir / f"LA1509_ray_diagram.{ext}", dpi=220, bbox_inches="tight")
# plt.close(fig)

print(f"N-BK7 index at {LAMBDA_UM*1000:.0f} nm: {n:.8f}")
print(f"Paraxial focus from front vertex: {x_para:.4f} mm")
print(f"Paraxial focus from rear surface: {x_para-T:.4f} mm")
print(f"Edge-ray focus from front vertex: {x_marginal:.4f} mm")
print(f"Edge-ray focus from rear surface: {x_marginal-T:.4f} mm")
print(f"Longitudinal spherical aberration (paraxial - marginal): {sa_longitudinal:.4f} mm")
print("Saved /mnt/data/LA1509_ray_diagram.png, .svg, .pdf")
