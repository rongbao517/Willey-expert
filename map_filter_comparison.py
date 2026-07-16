# -*- coding: utf-8 -*-
"""
Real-map before/after comparison of UAM candidate-site filtering.

Layout (saved as SVG)
─────────────────────
Left  : BEFORE – all 1,676 candidates, one uniform symbol
Right : AFTER  – retained (blue) + all excluded (red ×), one symbol each

Requires: geopandas, contextily, matplotlib, pyproj
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
import contextily as ctx
from pyproj import Transformer

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
INPUT_CSV = BASE_DIR / "Shanghaidata_final.csv"
OUT_SVG   = BASE_DIR / "map_filter_comparison.svg"

# ── filtering thresholds (same as filter_candidates.py) ─────────────────────
TOURIST_TYPE     = 1.0
SPORTS_TYPE      = 5.0
NOISE_THRESHOLD  = 0.80
DEMAND_THRESHOLD = 1303.0

# ── load & classify rows ──────────────────────────────────────────────────────
print("Loading data …")
with open(INPUT_CSV, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

def is_excluded(r):
    at = float(r["Area Type"])
    if at == TOURIST_TYPE or at == SPORTS_TYPE:     return True
    if float(r["noise"]) > NOISE_THRESHOLD:         return True
    if float(r["Total_demand"]) < DEMAND_THRESHOLD: return True
    return False

excluded = np.array([is_excluded(r) for r in rows])
lats = np.array([float(r["avg_lat"]) for r in rows])
lons = np.array([float(r["avg_lon"]) for r in rows])

n_total    = len(rows)
n_excluded = excluded.sum()
n_retained = n_total - n_excluded

# ── build GeoDataFrame (WGS-84 → Web Mercator for contextily) ────────────────
gdf = gpd.GeoDataFrame(
    {"excluded": excluded},
    geometry=[Point(lo, la) for lo, la in zip(lons, lats)],
    crs="EPSG:4326",
).to_crs(epsg=3857)

# ── map extent in Web Mercator ────────────────────────────────────────────────
pad = 0.01
transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
x_min, y_min = transformer.transform(lons.min() - pad, lats.min() - pad)
x_max, y_max = transformer.transform(lons.max() + pad, lats.max() + pad)

# ── figure ────────────────────────────────────────────────────────────────────
fig, (ax_before, ax_after) = plt.subplots(
    1, 2,
    figsize=(26, 13),
    gridspec_kw={"wspace": 0.03},
)
fig.patch.set_facecolor("#ffffff")
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.04)

TILE_SOURCE = ctx.providers.CartoDB.Positron
ZOOM        = 13

def setup_ax(ax):
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ctx.add_basemap(ax, crs="EPSG:3857", source=TILE_SOURCE, zoom=ZOOM,
                    attribution=False, reset_extent=False)
    # hide ticks/labels but keep the frame border visible
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_edgecolor("#aaaaaa")

# ─── LEFT: BEFORE — all candidates, single uniform style ─────────────────────
setup_ax(ax_before)

ax_before.scatter(
    gdf.geometry.x, gdf.geometry.y,
    color="#2166ac", s=60, alpha=0.65,
    linewidths=0, zorder=3,
)

ax_before.legend(
    handles=[Line2D([0], [0], marker="o", color="w",
                    markerfacecolor="#2166ac", markersize=18, alpha=0.8,
                    label=f"Candidate site  (n = {n_total:,})")],
    loc="lower left", fontsize=18,
    framealpha=0.92, edgecolor="#aaaaaa",
    markerscale=1.3,
)

# ─── RIGHT: AFTER — retained vs excluded, two symbols only ───────────────────
setup_ax(ax_after)

mask_kept = ~gdf["excluded"]
mask_excl =  gdf["excluded"]

# retained first (behind)
ax_after.scatter(
    gdf[mask_kept].geometry.x, gdf[mask_kept].geometry.y,
    color="#2166ac", s=60, alpha=0.65,
    linewidths=0, zorder=3,
)
# excluded on top
ax_after.scatter(
    gdf[mask_excl].geometry.x, gdf[mask_excl].geometry.y,
    color="#d73027", s=160, alpha=0.95,
    marker="x", linewidths=2.8, zorder=4,
)

ax_after.legend(
    handles=[
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="#2166ac", markersize=18, alpha=0.8,
               label=f"Retained candidate  (n = {n_retained:,})"),
        Line2D([0], [0], marker="x", color="#d73027",
               markersize=18, markeredgewidth=2.8,
               label=f"Excluded site  (n = {n_excluded})"),
    ],
    loc="lower left", fontsize=18,
    framealpha=0.92, edgecolor="#aaaaaa",
    markerscale=1.3, labelspacing=0.8,
)

# enforce extents again after all scatter calls
for ax in (ax_before, ax_after):
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

# ── attribution ───────────────────────────────────────────────────────────────
fig.text(0.5, 0.005,
         "Basemap © CartoDB contributors  |  Coordinates: WGS-84, projected EPSG:3857",
         ha="center", va="bottom", fontsize=10, color="#888888")

# ── save (respect subplots_adjust, do not use tight) ─────────────────────────
plt.savefig(OUT_SVG, format="svg", bbox_inches=None, dpi=150)
print(f"Saved → {OUT_SVG.name}")
plt.close(fig)
