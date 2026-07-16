# -*- coding: utf-8 -*-
# ==========================================================
# Plot the regenerated Stage-1 initial site-selection result (N=200,
# rule-filtered) on a real basemap of Shanghai, same style as
# visualize_selected_sites_map.py (CartoDB Positron, solid blue points).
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

fig, ax = plt.subplots(figsize=(9, 9), dpi=170)

gdf_sel.plot(ax=ax, color="#1f77b4", edgecolor="white", linewidth=0.5, markersize=60,
             marker="o", label="Stage-1 selected sites (N=200)")

xmin, ymin, xmax, ymax = gdf_sel.total_bounds
pad_x, pad_y = (xmax - xmin) * 0.1, (ymax - ymin) * 0.1
ax.set_xlim(xmin - pad_x, xmax + pad_x)
ax.set_ylim(ymin - pad_y, ymax + pad_y)

cx.add_basemap(ax, source=cx.providers.CartoDB.Positron, zoom=12)

ax.set_axis_off()
ax.legend(loc="upper right", frameon=True, fontsize=10)
ax.set_title("Shanghai UAM Vertiport Candidates — Stage-1 (N=200, rule-filtered)", fontsize=11)

plt.tight_layout()
out_png = BASE_DIR / "stage1_top200_filtered_map.png"
out_pdf = BASE_DIR / "stage1_top200_filtered_map.pdf"
plt.savefig(out_png, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print("saved:", out_png)
print("saved:", out_pdf)
