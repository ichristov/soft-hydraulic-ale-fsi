"""README cover image: the deformed channel, field only, no axis furniture.

Same look as the social card's panel but standalone and hi-res: 1800x450 at
dpi 200, which is the notebook's own 4:1 display aspect for this geometry.
Fluid velocity magnitude in Blues, solid displacement magnitude in hot_r,
deformed walls and interface as solid dark lines.

Field arrays come from field.npz, dumped by the steady 2D solver at N = 600.

Run: python3 make_cover.py   (writes assets/cover_image.png)
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import tri

INK = "#1A1A1A"

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "assets" / "cover_image.png"

d = np.load(HERE / "field.npz")
x_def, y_def = d["x_def"], d["y_def"]
cells, y_ref = d["plot_cells"], d["y_coords"]
split = float(d["fluid_split"])

y_tri_mean = np.mean(y_ref[cells], axis=1)
fluid = tri.Triangulation(x_def.copy(), y_def.copy(), cells.copy())
fluid.set_mask(y_tri_mean >= split)
solid = tri.Triangulation(x_def.copy(), y_def.copy(), cells.copy())
solid.set_mask(y_tri_mean < split)

fig = plt.figure(figsize=(9, 2.25), dpi=200)
fig.patch.set_facecolor("white")
# Small margin so the wall lines are not clipped by the figure edge.
ax = fig.add_axes([0.006, 0.012, 0.988, 0.976])

# Gouraud rather than tricontourf: no contour-polygon seams at any size.
ax.tripcolor(fluid, d["vmag"] / d["v_c"], shading="gouraud", cmap="Blues")
ax.tripcolor(solid, d["umag"] / d["u_c"], shading="gouraud", cmap="hot_r")

order = np.argsort(x_def)
for target, lw in ((split, 2.2), (y_ref.min(), 1.8), (y_ref.max(), 1.8)):
    on = np.isclose(y_ref, target, atol=1e-9)
    idx = order[on[order]]
    ax.plot(x_def[idx], y_def[idx], color=INK, linewidth=lw,
            solid_capstyle="round")

ax.set_xlim(x_def.min(), x_def.max())
ax.set_ylim(y_def.min() - 0.005, y_def.max() + 0.005)
ax.set_axis_off()

fig.savefig(OUT, dpi=200, facecolor="white")

# Flatten RGBA to opaque RGB, as for the card.
from PIL import Image
Image.open(OUT).convert("RGB").save(OUT, optimize=True)
print(f"wrote {OUT}")
