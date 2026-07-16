# -*- coding: utf-8 -*-
# ==========================================================
# Plot the regenerated Stage-1 initial site-selection result (N=200,
# rule-filtered) on a real basemap of Shanghai, same style as
# visualize_stage1_top200_map.py.
#
# v2: less elongated aspect ratio (extra horizontal padding instead of
# symmetric padding) and no title, per request.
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

df = pd.read_csv(BASE_DIR / "predictions_shanghai_ranked_filtered_top200.csv")
grid = pd.read_csv(BASE_DIR / "Shanghaidata_final.csv", encoding="utf-8-sig").reset_index(drop=True)

sel = df[df["selected"] == 1].copy().reset_index(drop=True)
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

# Target aspect ratio (height / width) of the final map box. Pull it down
# toward a wider, landscape-ish layout by adding extra horizontal padding
# rather than shrinking the vertical padding.
TARGET_RATIO = 0.8
BASE_PAD_FRAC = 0.1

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

gdf_sel.plot(ax=ax, color="#1f77b4", edgecolor="white", linewidth=0.5, markersize=60,
             marker="o", label="Stage-1 selected sites (N=200)")

ax.set_xlim(xmin - pad_x, xmax + pad_x)
ax.set_ylim(ymin - pad_y, ymax + pad_y)

cx.add_basemap(ax, source=cx.providers.CartoDB.Positron, zoom=12)

ax.set_axis_off()
ax.legend(loc="upper right", frameon=True, fontsize=10)

plt.tight_layout()
out_png = BASE_DIR / "stage1_top200_filtered_map_v2.png"
out_pdf = BASE_DIR / "stage1_top200_filtered_map_v2.pdf"
plt.savefig(out_png, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print("saved:", out_png)
print("saved:", out_pdf)
