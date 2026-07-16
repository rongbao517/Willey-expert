# -*- coding: utf-8 -*-
# ==========================================================
# Plot the K=30 filtered site-selection result on a real OpenStreetMap
# basemap of Shanghai. Shows only the 30 selected sites, as solid blue
# points (matching the shanghai_NSGA1_points_all reference figure style).
#
# v2: less elongated aspect ratio (extra horizontal padding instead of
# symmetric padding, since the raw data extent is much taller than wide),
# and no title, per request.
# ==========================================================
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import contextily as cx
from shapely.geometry import Point

BASE_DIR = Path(__file__).parent

sel = pd.read_csv(BASE_DIR / "selected_sites_K30_v3_filtered.csv")
grid = pd.read_csv(BASE_DIR / "Shanghaidata_final.csv", encoding="utf-8-sig").reset_index(drop=True)

sel_geo = grid.iloc[sel["idx"].astype(int)][["avg_lat", "avg_lon"]].reset_index(drop=True)
sel = sel.join(sel_geo)

def to_gdf(df, lat="avg_lat", lon="avg_lon"):
    g = gpd.GeoDataFrame(
        df.copy(),
        geometry=[Point(xy) for xy in zip(df[lon], df[lat])],
        crs="EPSG:4326",
    )
    return g.to_crs(epsg=3857)

gdf_sel = to_gdf(sel)

# Target aspect ratio (height / width) of the final map box. The raw data
# extent has ratio ~1.46 (much taller than wide); pull it down toward a
# square-ish layout by adding extra horizontal padding rather than
# shrinking the vertical padding.
TARGET_RATIO = 1.0
BASE_PAD_FRAC = 0.15

xmin, ymin, xmax, ymax = gdf_sel.total_bounds
w0, h0 = xmax - xmin, ymax - ymin

pad_y = h0 * BASE_PAD_FRAC
padded_h = h0 + 2 * pad_y

padded_w_needed = padded_h / TARGET_RATIO
pad_x = max(w0 * BASE_PAD_FRAC, (padded_w_needed - w0) / 2)
padded_w = w0 + 2 * pad_x

fig_h = 9
fig_w = fig_h / (padded_h / padded_w)
fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=170)

gdf_sel.plot(ax=ax, color="#1f77b4", edgecolor="white", linewidth=0.8, markersize=200,
             marker="o", label="Selected sites (K=30)")

ax.set_xlim(xmin - pad_x, xmax + pad_x)
ax.set_ylim(ymin - pad_y, ymax + pad_y)

cx.add_basemap(ax, source=cx.providers.CartoDB.Positron, zoom=12)

ax.set_axis_off()
ax.legend(loc="upper right", frameon=True, fontsize=10)

plt.tight_layout()
out_png = BASE_DIR / "selected_sites_K30_v3_filtered_map_v2.png"
out_pdf = BASE_DIR / "selected_sites_K30_v3_filtered_map_v2.pdf"
plt.savefig(out_png, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print("saved:", out_png)
print("saved:", out_pdf)
