# -*- coding: utf-8 -*-
"""
Candidate-site pre-filtering for UAM site selection.

Filtering rules (applied sequentially, each point counted once):
  Rule 1 – Tourist attraction:     Area Type == 1.0
  Rule 2 – Sports / recreation:    Area Type == 5.0
  Rule 3 – High noise environment: noise > 0.80
  Rule 4 – Extremely low demand:   Total_demand < 1303

Outputs
-------
  filtered_candidates.csv   – retained sites (≈1 558 rows)
  filter_summary.csv        – per-rule exclusion counts
  filter_visualization.svg  – spatial before/after map + bar chart
"""

import csv
import ast
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent
INPUT_CSV = BASE_DIR / "Shanghaidata_final.csv"
OUT_CSV   = BASE_DIR / "filtered_candidates.csv"
SUM_CSV   = BASE_DIR / "filter_summary.csv"
FIG_SVG   = BASE_DIR / "filter_visualization.svg"

# ── thresholds ────────────────────────────────────────────────────────────────
TOURIST_TYPE     = 1.0
SPORTS_TYPE      = 5.0
NOISE_THRESHOLD  = 0.80     # exclusive: noise > 0.80
DEMAND_THRESHOLD = 1303.0   # exclusive: Total_demand < 1303  (≤1302)

# ── rule labels & palette ────────────────────────────────────────────────────
RULE_LABELS = {
    "tourist":   "Tourist attraction (Area Type 1)",
    "sports":    "Sports / recreation (Area Type 5)",
    "hi_noise":  "High noise (noise > 0.80)",
    "low_demand":"Extremely low demand (Total_demand < 1303)",
    "kept":      "Retained candidate",
}
COLORS = {
    "tourist":    "#e74c3c",   # red
    "sports":     "#e67e22",   # orange
    "hi_noise":   "#9b59b6",   # purple
    "low_demand": "#3498db",   # blue
    "kept":       "#2ecc71",   # green
}

# ── load data ─────────────────────────────────────────────────────────────────
print(f"Reading {INPUT_CSV} …")
with open(INPUT_CSV, encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

total_before = len(rows)
print(f"  Total candidate points: {total_before}")

# ── apply filters sequentially ────────────────────────────────────────────────
excluded_ids = {}   # grid_id → rule_name  (first matching rule wins)

for r in rows:
    gid  = r["Grid ID"]
    atype = float(r["Area Type"])
    noise = float(r["noise"])
    td    = float(r["Total_demand"])

    if atype == TOURIST_TYPE:
        excluded_ids[gid] = "tourist"
    elif atype == SPORTS_TYPE:
        excluded_ids[gid] = "sports"
    elif noise > NOISE_THRESHOLD:
        excluded_ids[gid] = "hi_noise"
    elif td < DEMAND_THRESHOLD:
        excluded_ids[gid] = "low_demand"

# ── tally per rule ────────────────────────────────────────────────────────────
from collections import Counter
rule_counts = Counter(excluded_ids.values())
total_excluded = len(excluded_ids)
total_retained = total_before - total_excluded

print("\nExclusion summary:")
print(f"  {'Rule':<45}  {'Count':>6}")
print(f"  {'-'*45}  {'-'*6}")
for rule in ["tourist", "sports", "hi_noise", "low_demand"]:
    print(f"  {RULE_LABELS[rule]:<45}  {rule_counts[rule]:>6}")
print(f"  {'-'*45}  {'-'*6}")
print(f"  {'Total excluded':<45}  {total_excluded:>6}")
print(f"  {'Total retained':<45}  {total_retained:>6}")
pct = total_excluded / total_before * 100
print(f"  Exclusion rate: {pct:.1f}%")

# ── write filtered CSV ────────────────────────────────────────────────────────
with open(INPUT_CSV, encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    kept_rows = [r for r in reader if r["Grid ID"] not in excluded_ids]

with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(kept_rows)
print(f"\nFiltered candidates saved → {OUT_CSV.name}  ({len(kept_rows)} rows)")

# ── write summary CSV ─────────────────────────────────────────────────────────
with open(SUM_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["rule", "label", "count"])
    for rule in ["tourist", "sports", "hi_noise", "low_demand"]:
        writer.writerow([rule, RULE_LABELS[rule], rule_counts[rule]])
    writer.writerow(["total_excluded", "Total excluded", total_excluded])
    writer.writerow(["total_retained", "Total retained", total_retained])
print(f"Summary saved → {SUM_CSV.name}")

# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

lats  = np.array([float(r["avg_lat"])       for r in rows])
lons  = np.array([float(r["avg_lon"])       for r in rows])
noises = np.array([float(r["noise"])        for r in rows])
tds   = np.array([float(r["Total_demand"])  for r in rows])
gids  = [r["Grid ID"] for r in rows]

# Assign category per point
categories = []
for r in rows:
    gid = r["Grid ID"]
    if gid in excluded_ids:
        categories.append(excluded_ids[gid])
    else:
        categories.append("kept")
categories = np.array(categories)

# ── figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor("#fafafa")
gs = gridspec.GridSpec(
    2, 3,
    figure=fig,
    left=0.05, right=0.97,
    top=0.91, bottom=0.07,
    wspace=0.32, hspace=0.40,
)

# ── colour arrays ─────────────────────────────────────────────────────────────
point_colors = np.array([COLORS[c] for c in categories])
draw_order   = ["kept", "tourist", "sports", "hi_noise", "low_demand"]
alpha_map    = {"kept": 0.25, "tourist": 0.85, "sports": 0.95,
                "hi_noise": 0.85, "low_demand": 0.85}
size_map     = {"kept": 6, "tourist": 22, "sports": 60,
                "hi_noise": 22, "low_demand": 28}

# ── Panel A: spatial overview (all points) ────────────────────────────────────
ax_map = fig.add_subplot(gs[0, :2])
ax_map.set_facecolor("#f0f4f8")

for cat in draw_order:
    mask = categories == cat
    ax_map.scatter(
        lons[mask], lats[mask],
        c=COLORS[cat],
        s=size_map[cat],
        alpha=alpha_map[cat],
        linewidths=0,
        label=f"{RULE_LABELS[cat]} (n={mask.sum()})",
        zorder=2 if cat == "kept" else 3,
        rasterized=False,
    )

ax_map.set_xlabel("Longitude", fontsize=11)
ax_map.set_ylabel("Latitude", fontsize=11)
ax_map.set_title("A  |  Candidate Sites: Spatial Distribution (Before Filtering)",
                 fontsize=12, fontweight="bold", pad=8)
ax_map.legend(
    loc="lower left",
    fontsize=8.5,
    framealpha=0.85,
    markerscale=1.4,
    edgecolor="#cccccc",
)
ax_map.grid(True, alpha=0.3, linewidth=0.5)

# ── Panel B: before/after bar chart ───────────────────────────────────────────
ax_bar = fig.add_subplot(gs[0, 2])
ax_bar.set_facecolor("#f0f4f8")

bar_labels  = ["Before\nFiltering", "After\nFiltering"]
bar_values  = [total_before, total_retained]
bar_colors  = ["#95a5a6", "#2ecc71"]
bars = ax_bar.bar(bar_labels, bar_values, color=bar_colors, width=0.45,
                  edgecolor="white", linewidth=1.2)

for bar, val in zip(bars, bar_values):
    ax_bar.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 8,
                f"{val:,}", ha="center", va="bottom", fontsize=12, fontweight="bold")

ax_bar.set_ylim(0, total_before * 1.12)
ax_bar.set_ylabel("Number of candidate sites", fontsize=10)
ax_bar.set_title("B  |  Before vs After\nFiltering", fontsize=12,
                 fontweight="bold", pad=8)
ax_bar.tick_params(axis="x", labelsize=11)
ax_bar.grid(axis="y", alpha=0.4, linewidth=0.5)
ax_bar.spines[["top", "right"]].set_visible(False)

# ── Panel C: exclusion breakdown stacked bar ──────────────────────────────────
ax_stack = fig.add_subplot(gs[1, 0])
ax_stack.set_facecolor("#f0f4f8")

excl_rules   = ["tourist", "sports", "hi_noise", "low_demand"]
excl_counts  = [rule_counts[r] for r in excl_rules]
excl_colors  = [COLORS[r] for r in excl_rules]
excl_labels  = ["Tourist\nattraction\n(n=79)",
                "Sports /\nrecreation\n(n=1)",
                "High noise\n(n=31)",
                "Extremely\nlow demand\n(n=7)"]

bars2 = ax_stack.bar(excl_labels, excl_counts, color=excl_colors,
                     width=0.55, edgecolor="white", linewidth=1.2)
for bar, val in zip(bars2, excl_counts):
    ax_stack.text(bar.get_x() + bar.get_width() / 2,
                  bar.get_height() + 0.3,
                  str(val), ha="center", va="bottom", fontsize=11, fontweight="bold")

ax_stack.set_ylabel("Excluded sites", fontsize=10)
ax_stack.set_title("C  |  Exclusion Count\nby Rule", fontsize=12,
                   fontweight="bold", pad=8)
ax_stack.set_ylim(0, max(excl_counts) * 1.20)
ax_stack.tick_params(axis="x", labelsize=8.5)
ax_stack.grid(axis="y", alpha=0.4, linewidth=0.5)
ax_stack.spines[["top", "right"]].set_visible(False)

# ── Panel D: noise distribution (kept vs excluded) ────────────────────────────
ax_noise = fig.add_subplot(gs[1, 1])
ax_noise.set_facecolor("#f0f4f8")

mask_kept = categories == "kept"
mask_excl = ~mask_kept

bins = np.linspace(noises.min(), noises.max(), 35)
ax_noise.hist(noises[mask_kept], bins=bins, color=COLORS["kept"],
              alpha=0.65, label=f"Retained (n={mask_kept.sum()})", density=True)
ax_noise.hist(noises[mask_excl], bins=bins, color="#e74c3c",
              alpha=0.65, label=f"Excluded (n={mask_excl.sum()})", density=True)
ax_noise.axvline(NOISE_THRESHOLD, color="#7f8c8d", linestyle="--",
                 linewidth=1.4, label=f"Noise threshold ({NOISE_THRESHOLD})")

ax_noise.set_xlabel("Noise score", fontsize=10)
ax_noise.set_ylabel("Density", fontsize=10)
ax_noise.set_title("D  |  Noise Score Distribution\n(Retained vs Excluded)",
                   fontsize=12, fontweight="bold", pad=8)
ax_noise.legend(fontsize=8.5, framealpha=0.85, edgecolor="#cccccc")
ax_noise.grid(alpha=0.3, linewidth=0.5)
ax_noise.spines[["top", "right"]].set_visible(False)

# ── Panel E: demand distribution (log scale) ──────────────────────────────────
ax_dem = fig.add_subplot(gs[1, 2])
ax_dem.set_facecolor("#f0f4f8")

# Clip Total_demand to >0 for log-scale histogram
td_kept = tds[mask_kept & (tds > 0)]
td_excl = tds[mask_excl & (tds > 0)]

if len(td_kept) and len(td_excl):
    all_pos = np.concatenate([td_kept, td_excl])
    log_bins = np.logspace(
        np.floor(np.log10(all_pos.min())),
        np.ceil(np.log10(all_pos.max())),
        35
    )
    ax_dem.hist(td_kept, bins=log_bins, color=COLORS["kept"],
                alpha=0.65, label=f"Retained", density=True)
    ax_dem.hist(td_excl, bins=log_bins, color="#e74c3c",
                alpha=0.65, label=f"Excluded", density=True)
    ax_dem.axvline(DEMAND_THRESHOLD, color="#7f8c8d", linestyle="--",
                   linewidth=1.4, label=f"Demand threshold ({int(DEMAND_THRESHOLD)})")
    ax_dem.set_xscale("log")

ax_dem.set_xlabel("Total demand (log scale)", fontsize=10)
ax_dem.set_ylabel("Density", fontsize=10)
ax_dem.set_title("E  |  Total Demand Distribution\n(Retained vs Excluded)",
                 fontsize=12, fontweight="bold", pad=8)
ax_dem.legend(fontsize=8.5, framealpha=0.85, edgecolor="#cccccc")
ax_dem.grid(alpha=0.3, linewidth=0.5, which="both")
ax_dem.spines[["top", "right"]].set_visible(False)

# ── title banner ──────────────────────────────────────────────────────────────
fig.suptitle(
    f"Candidate Site Pre-Filtering  │  "
    f"{total_before:,} → {total_retained:,} sites  "
    f"({total_excluded} excluded, {pct:.1f}%)",
    fontsize=14, fontweight="bold", y=0.975,
)

# ── save ─────────────────────────────────────────────────────────────────────
plt.savefig(FIG_SVG, format="svg", bbox_inches="tight", dpi=150)
print(f"Visualization saved → {FIG_SVG.name}")
plt.close(fig)
