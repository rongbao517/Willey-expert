# -*- coding: utf-8 -*-
# Symmetric haversine distance matrix for the K=10 selected vertiports
# (selected_sites_K10_v2.csv). Same method as the existing K=30 distance
# files: great-circle distance between each site's Grid ID centroid
# (avg_lat/avg_lon from Shanghaidata_final.csv), R = 6371 km.
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent

sites = pd.read_csv(BASE_DIR / "selected_sites_K10_v2.csv")
grid_coords = (
    pd.read_csv(BASE_DIR / "Shanghaidata_final.csv")
    .rename(columns=lambda c: c.strip())
    .drop_duplicates(subset="Grid ID")
    .set_index("Grid ID")[["avg_lat", "avg_lon"]]
)

n = len(sites)
labels = [f"vertiport{i+1}" for i in range(n)]
grid_ids = sites["Grid ID"].to_numpy()
lat = grid_coords.loc[grid_ids, "avg_lat"].to_numpy()
lon = grid_coords.loc[grid_ids, "avg_lon"].to_numpy()


def haversine_km(lat1, lon1, lat2, lon2, R=6371.0):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


dist = np.zeros((n, n))
for i in range(n):
    dist[i] = haversine_km(lat[i], lon[i], lat, lon)

matrix_df = pd.DataFrame(dist, index=labels, columns=labels)
matrix_df.index.name = "vertiport_id"
matrix_df.to_csv(BASE_DIR / "vertiport_distance_matrix_K10_km.csv")

long_rows = []
for i in range(n):
    for j in range(n):
        if i == j:
            continue
        long_rows.append(
            {
                "vertiport_a": labels[i],
                "vertiport_b": labels[j],
                "grid_id_a": grid_ids[i],
                "grid_id_b": grid_ids[j],
                "distance_km": dist[i, j],
            }
        )
pd.DataFrame(long_rows).to_csv(BASE_DIR / "vertiport_distance_long_K10.csv", index=False)

print("对称距离矩阵已保存：vertiport_distance_matrix_K10_km.csv")
print("长表已保存：vertiport_distance_long_K10.csv")
print(matrix_df.round(3))
