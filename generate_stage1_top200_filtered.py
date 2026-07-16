# -*- coding: utf-8 -*-
# ==========================================================
# Regenerate the Stage-1 initial site-selection result (N=200) using the
# revised rule-based pre-filter (filter_candidates.py rules), applied to
# the full 1676-candidate ranked table (predictions_shanghai_ranked.csv).
#
# Note: the original script that produced the "selected" column in
# predictions_shanghai_ranked.csv (187 points) could not be located in
# this project directory, and its selection is NOT a simple top-K by
# `score` (only 73/187 overlap with a naive top-187-by-score cut) --
# it likely involved extra logic (e.g. spatial diversity) that is lost.
# Since `score` (composite of dem_score/quiet_score/stab_score) is still
# a valid, available ranking signal, this script:
#   1. applies the 4 revised rules directly to all 1676 raw candidates
#      (Tourist Area Type==1.0, Sports Area Type==5.0, noise>0.80,
#      Total_demand<1303) -> 1558 candidates remain
#   2. ranks the surviving 1558 candidates by `score` (descending)
#   3. takes the top 200 as the new Stage-1 selection
# ==========================================================
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
RANK_CSV = BASE_DIR / "predictions_shanghai_ranked.csv"
GRID_CSV = BASE_DIR / "Shanghaidata_final.csv"
OUT_CSV = BASE_DIR / "predictions_shanghai_ranked_filtered_top200.csv"

N_SELECT = 200
TOURIST_TYPE, SPORTS_TYPE, NOISE_THRESHOLD, DEMAND_THRESHOLD = 1.0, 5.0, 0.80, 1303.0

df = pd.read_csv(RANK_CSV).reset_index(drop=True)
grid = pd.read_csv(GRID_CSV, encoding="utf-8-sig").reset_index(drop=True)
rows = grid.iloc[df["idx"].astype(int)].reset_index(drop=True)

atype = rows["Area Type"].astype(float)
noise = rows["noise"].astype(float)
td = rows["Total_demand"].astype(float)

excluded_mask = (
    (atype == TOURIST_TYPE) | (atype == SPORTS_TYPE) |
    (noise > NOISE_THRESHOLD) | (td < DEMAND_THRESHOLD)
)
print(f"Raw candidates:            {len(df)}")
print(f"Excluded by rule filter:   {int(excluded_mask.sum())}")
print(f"Remaining after filter:    {int((~excluded_mask).sum())}")

df_filtered = df.loc[~excluded_mask.to_numpy()].copy()
df_filtered = df_filtered.sort_values("score", ascending=False).reset_index(drop=True)

df_out = df.copy()
df_out["selected"] = 0
top200_idx = df_filtered.iloc[:N_SELECT]["idx"].tolist()
df_out.loc[df_out["idx"].isin(top200_idx), "selected"] = 1

print(f"New Stage-1 selection:     {int((df_out['selected'] == 1).sum())} (target {N_SELECT})")

old_sel = set(df.loc[df["selected"] == 1, "idx"])
new_sel = set(top200_idx)
print(f"Overlap with old 187-point selection: {len(old_sel & new_sel)}/187")

df_out.to_csv(OUT_CSV, index=False)
print("saved:", OUT_CSV)
