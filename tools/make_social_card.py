"""Social preview card for soft-hydraulic-ale-fsi (Settings > General > Social preview).

Makes a 1280x640 PNG: title block on top, the computed deformed channel with
fluid velocity magnitude and solid displacement magnitude across the full width.
All content stays inside GitHub's 80 px safe border. Arial is used because
Matplotlib cannot pick the bold weight inside Helvetica.ttc on macOS.

Field arrays come from field.npz, dumped by the steady 2D solver notebook.

Run: python3 make_social_card.py   (writes assets/social-card.png)

Upload the result by hand: GitHub Settings > General > Social preview. GitHub
does not read it from the repository. Needs the N = 600 mesh; the draft N = 150
mesh streaks badly under smooth shading.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import tri

plt.rcParams["font.family"] = "Arial"
plt.rcParams["mathtext.fontset"] = "stix"

VERM = "#D55E00"   # Okabe-Ito vermillion, accent line
INK = "#1A1A1A"
GRAY = "#555555"

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "assets" / "social-card.png"

d = np.load(HERE / "field.npz")
x_def, y_def = d["x_def"], d["y_def"]
cells, y_ref = d["plot_cells"], d["y_coords"]
split = float(d["fluid_split"])

# Same masked pair of triangulations the notebook uses: fluid below the
# interface, solid above, both drawn on the deformed coordinates.
y_tri_mean = np.mean(y_ref[cells], axis=1)
fluid = tri.Triangulation(x_def.copy(), y_def.copy(), cells.copy())
fluid.set_mask(y_tri_mean >= split)
solid = tri.Triangulation(x_def.copy(), y_def.copy(), cells.copy())
solid.set_mask(y_tri_mean < split)

fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
fig.patch.set_facecolor("white")   # opaque: the cover PNG is RGBA

# --- title block, left edge on the 80 px safe line (80/1280 = 0.0625) ---
fig.text(0.0625, 0.855, "soft-hydraulic-ale-fsi", color=VERM, fontsize=30,
         fontweight="bold", va="top")
# The two black lines sit tight as one title unit; the big gaps go above and
# below that unit, separating it from the orange repo name and the gray line.
fig.text(0.0625, 0.7422, "Soft hydraulics:", color=INK, fontsize=44,
         fontweight="bold", va="top")
fig.text(0.0625, 0.6359, "fluid–structure interactions at the microscale",
         color=INK, fontsize=30, fontweight="bold", va="top")
fig.text(0.0625, 0.5359,
         "FEniCSx/DOLFINx · 2D & 3D · steady & transient · Jupyter notebooks",
         color=GRAY, fontsize=25, va="top")

# --- field panel, full safe width (80..1200 px), no ticks or colorbars ---
ax = fig.add_axes([0.0625, 0.135, 0.875, 0.318])
# Gouraud shading rather than the notebook's tricontourf: at this panel height
# the thin contour polygons seam into visible vertical streaks.
ax.tripcolor(fluid, d["vmag"] / d["v_c"], shading="gouraud", cmap="Blues")
ax.tripcolor(solid, d["umag"] / d["u_c"], shading="gouraud", cmap="hot_r")

# Deformed fluid-solid interface and outer walls as solid dark lines, so the
# channel shape still reads where the velocity is low.
order = np.argsort(x_def)
for target, lw in ((split, 3.0), (y_ref.min(), 2.5), (y_ref.max(), 2.5)):
    on = np.isclose(y_ref, target, atol=1e-9)
    idx = order[on[order]]
    ax.plot(x_def[idx], y_def[idx], color=INK, linewidth=lw,
            solid_capstyle="round")

ax.set_xlim(x_def.min(), x_def.max())
ax.set_ylim(y_def.min() - 0.01, y_def.max() + 0.01)
ax.set_axis_off()

fig.savefig(OUT, dpi=100, facecolor="white")

# Matplotlib writes RGBA; flatten to opaque RGB so feeds cannot composite the
# alpha channel against a dark background.
from PIL import Image
Image.open(OUT).convert("RGB").save(OUT)
print(f"wrote {OUT}")
