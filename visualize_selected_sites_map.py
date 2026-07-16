# -*- coding: utf-8 -*-
# ==========================================================
# Plot the K=30 filtered site-selection result on a real OpenStreetMap
# basemap of Shanghai. Shows only the 30 selected sites, as solid blue
# points (matching the shanghai_NSGA1_points_all reference figure style).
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

fig, ax = plt.subplots(figsize=(9, 9), dpi=170)

gdf_sel.plot(ax=ax, color="#1f77b4", edgecolor="white", linewidth=0.8, markersize=200,
             marker="o", label="Selected sites (K=30)")

xmin, ymin, xmax, ymax = gdf_sel.total_bounds
pad_x, pad_y = (xmax - xmin) * 0.15, (ymax - ymin) * 0.15
ax.set_xlim(xmin - pad_x, xmax + pad_x)
ax.set_ylim(ymin - pad_y, ymax + pad_y)

cx.add_basemap(ax, source=cx.providers.CartoDB.Positron, zoom=12)

ax.set_axis_off()
ax.legend(loc="upper right", frameon=True, fontsize=10)
ax.set_title("Shanghai UAM Vertiport Site Selection — K=30", fontsize=11)

plt.tight_layout()
out_png = BASE_DIR / "selected_sites_K30_v3_filtered_map.png"
out_pdf = BASE_DIR / "selected_sites_K30_v3_filtered_map.pdf"
plt.savefig(out_png, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print("saved:", out_png)
print("saved:", out_pdf)
