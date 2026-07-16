"""
AGG-DGRU vs STTransformer — inference profiling comparison.
Outputs:
  STTransformer-Binary-output/model_comparison.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SAVE_DIR = Path("/home/b5by/zhirong.b5by/work/willey revise/saved_models")
OUT_DIR  = Path("/home/b5by/zhirong.b5by/work/willey revise/STTransformer-Binary-output")
OUT_DIR.mkdir(exist_ok=True)

gru = pd.read_csv(SAVE_DIR / "agg_dgru_inference_profile.csv")
stt = pd.read_csv(SAVE_DIR / "stt_inference_profile.csv")

# align on common N values
merged = pd.merge(gru, stt, on="N", suffixes=("_gru", "_stt"))
N      = merged["N"].values
t_gru  = merged["inference_time_ms_gru"].values
t_stt  = merged["inference_time_ms_stt"].values
m_gru  = merged["peak_memory_mb_gru"].values
m_stt  = merged["peak_memory_mb_stt"].values

time_ratio   = t_stt / t_gru     # >1 means STT is slower
mem_ratio    = m_stt / m_gru     # <1 means STT uses less memory
speedup      = t_gru / t_stt     # >1 means GRU is faster than STT

# ── stdout table ──────────────────────────────────────────────────────
header = (f"{'N':>6}  {'GRU time':>10}  {'STT time':>10}  {'time×':>7}"
          f"  {'GRU mem':>9}  {'STT mem':>9}  {'mem×':>6}")
sep    = "-" * len(header)
print(sep)
print("AGG-DGRU  vs  STTransformer  —  Inference Profiling Comparison")
print(sep)
print(header)
print(sep)
for i, n in enumerate(N):
    print(f"{int(n):>6}  {t_gru[i]:>9.2f}ms  {t_stt[i]:>9.2f}ms  {time_ratio[i]:>6.2f}x"
          f"  {m_gru[i]:>8.0f}MB  {m_stt[i]:>8.0f}MB  {mem_ratio[i]:>5.2f}x")
print(sep)

n_full = N[-1]
print(f"\nAt N={int(n_full)} (full dataset):")
print(f"  Inference time  — GRU {t_gru[-1]:.2f} ms  |  STT {t_stt[-1]:.2f} ms  "
      f"({'STT slower' if time_ratio[-1] > 1 else 'STT faster'} by {abs(time_ratio[-1]-1)*100:.1f}%)")
print(f"  Peak GPU memory — GRU {m_gru[-1]:.0f} MB  |  STT {m_stt[-1]:.0f} MB  "
      f"(STT {'saves' if mem_ratio[-1] < 1 else 'uses'} {abs(1-mem_ratio[-1])*100:.1f}%)")

# ── figure ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("AGG-DGRU vs STTransformer — Inference Profiling", fontsize=14, fontweight="bold")

C_GRU = "#4878CF"
C_STT = "#E85D04"

# (0,0) Inference time
ax = axes[0, 0]
ax.plot(N, t_gru, marker="o", color=C_GRU, label="AGG-DGRU", linewidth=2)
ax.plot(N, t_stt, marker="s", color=C_STT, label="STTransformer", linewidth=2)
ax.set_xlabel("Grid nodes N")
ax.set_ylabel("Inference time (ms)")
ax.set_title("Inference Time vs N")
ax.legend()
ax.grid(True, alpha=0.3)

# (0,1) Peak GPU memory
ax = axes[0, 1]
ax.plot(N, m_gru, marker="o", color=C_GRU, label="AGG-DGRU", linewidth=2)
ax.plot(N, m_stt, marker="s", color=C_STT, label="STTransformer", linewidth=2)
ax.set_xlabel("Grid nodes N")
ax.set_ylabel("Peak GPU memory (MB)")
ax.set_title("Peak GPU Memory vs N")
ax.legend()
ax.grid(True, alpha=0.3)

# (1,0) Memory ratio (GRU / STT — how many times more memory GRU uses)
ax = axes[1, 0]
mem_gru_over_stt = m_gru / m_stt
ax.bar(N, mem_gru_over_stt, width=np.diff(N, prepend=N[0]-150).clip(80),
       color="#6DB33F", alpha=0.8, edgecolor="white")
ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
for i, (n, v) in enumerate(zip(N, mem_gru_over_stt)):
    ax.text(n, v + 0.03, f"{v:.2f}×", ha="center", va="bottom", fontsize=8)
ax.set_xlabel("Grid nodes N")
ax.set_ylabel("GRU memory / STT memory")
ax.set_title("Memory Savings Ratio\n(how many × more memory GRU uses vs STT)")
ax.grid(True, alpha=0.3, axis="y")

# (1,1) Summary table
ax = axes[1, 1]
ax.axis("off")
rows = [
    ["Metric", "AGG-DGRU", "STTransformer", "Δ"],
]
for i, n in enumerate(N):
    tdiff = f"+{(time_ratio[i]-1)*100:.1f}% slower" if time_ratio[i] > 1 else f"{(1-time_ratio[i])*100:.1f}% faster"
    mdiff = f"−{(1-mem_ratio[i])*100:.1f}% mem" if mem_ratio[i] < 1 else f"+{(mem_ratio[i]-1)*100:.1f}% mem"
    rows.append([
        f"N={int(n)}",
        f"{t_gru[i]:.2f} ms / {m_gru[i]:.0f} MB",
        f"{t_stt[i]:.2f} ms / {m_stt[i]:.0f} MB",
        f"{tdiff}\n{mdiff}",
    ])
tbl = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(7.5)
tbl.scale(1.0, 1.5)
ax.set_title("Summary (time / peak memory per N)", pad=12)

plt.tight_layout()
out = OUT_DIR / "model_comparison.png"
plt.savefig(str(out), dpi=150, bbox_inches="tight")
print(f"\nFigure saved: {out}")
