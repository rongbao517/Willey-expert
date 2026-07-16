# -*- coding: utf-8 -*-
"""
Zone-centroid lat/lon for the demand-prediction K-zone clustering
(extract_shanghai_od_matrix_zones.py). That script computes
KMeans(...).cluster_centers_ in memory to build the Haversine adjacency
matrix (shanghai_adj_matrix_zones_k{K}.csv) but never writes the centroid
coordinates themselves to disk -- this script reproduces the identical
clustering (same source sites, same random_state/n_init) purely to export
those centroids.

NOT to be confused with:
  - selected_sites_K10_v2.csv / vertiport_distance_matrix_K10_km.csv
    (../): the K=10 NSGA-II *site-selection* result (10 individual
    vertiport locations, chosen by demand/noise/price/distance objectives).
  - shanghai_site_to_zone_k{K}.csv (this dir): per-site rows (one row per
    original K=30 selected site) with a zone-id column, i.e. site -> zone
    membership at site-level granularity, not zone-level centroids.

This script's output (shanghai_zone_centers_k{K}.csv) is the missing
zone-level centroid table: one row per zone, with the zone's KMeans
centroid lat/lon -- used e.g. if you need to plot/label the K zones from
the demand-prediction pipeline (train_shanghai_od_gru.py etc.) on a map.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans

WILLEY_DIR = Path(__file__).parent.parent
SITES_CSV = WILLEY_DIR / "selected_sites_K30.csv"
GRID_CSV = WILLEY_DIR / "Shanghaidata_final.csv"
OUT_DIR = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10, help="number of zones (must match the extract_shanghai_od_matrix_zones.py run)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    K = args.k

    sites = pd.read_csv(SITES_CSV)
    grid = pd.read_csv(GRID_CSV).reset_index(drop=True)
    meta = grid.iloc[sites["idx"].astype(int)][["Grid ID", "avg_lat", "avg_lon"]].reset_index(drop=True)

    coords = meta[["avg_lat", "avg_lon"]].to_numpy()
    km = KMeans(n_clusters=K, random_state=args.seed, n_init=10).fit(coords)
    meta["zone"] = km.labels_

    # sanity check against the existing site->zone file, if present, to
    # confirm this reproduces the same clustering used by the demand model
    existing_path = OUT_DIR / f"shanghai_site_to_zone_k{K}.csv"
    if existing_path.exists():
        existing = pd.read_csv(existing_path)
        matches = (meta["zone"].astype(int) == existing["zone"].astype(int)).all()
        print(f"matches existing {existing_path.name}: {matches}")
        if not matches:
            raise RuntimeError(
                f"zone assignment does not match {existing_path.name} -- "
                "source sites or KMeans params have diverged from the demand pipeline"
            )

    centers = pd.DataFrame(km.cluster_centers_, columns=["center_lat", "center_lon"])
    centers.insert(0, "zone", range(K))
    centers["n_sites"] = pd.Series(meta["zone"]).value_counts().reindex(range(K), fill_value=0).to_numpy()

    out_csv = OUT_DIR / f"shanghai_zone_centers_k{K}.csv"
    centers.to_csv(out_csv, index=False)
    print(f"saved zone centroids -> {out_csv}")
    print(centers)


if __name__ == "__main__":
    main()
