from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path("/home/b5by/zhirong.b5by/work/willey revise")
OUT_DIR = PROJECT / "nsga_complexity"
SUMMARY = OUT_DIR / "direct_vs_twostage_summary.csv"
RUNTIME = OUT_DIR / "direct_vs_twostage_runtime.csv"

RETAINED_M = 1000


def fit_power(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = (x > 0) & (y > 0)
    return float(np.polyfit(np.log10(x[mask]), np.log10(y[mask]), 1)[0])


def annotate_points(ax, x, y, labels, dy=0.0, fontsize=8):
    for xi, yi, label in zip(x, y, labels):
        ax.annotate(
            label,
            (xi, yi),
            textcoords="offset points",
            xytext=(0, 7 + dy),
            ha="center",
            fontsize=fontsize,
        )


def main():
    df = pd.read_csv(SUMMARY).sort_values("N")
    raw = pd.read_csv(RUNTIME).sort_values(["N", "seed"])

    N = df["N"].to_numpy(float)
    direct = df["direct_median"].to_numpy(float)
    proposed = df["twostage_median"].to_numpy(float)
    speedup = df["speedup_median"].to_numpy(float)
    stage1 = df["stage1_median"].to_numpy(float)
    stage2 = df["stage2_median"].to_numpy(float)
    proposed_vars = np.minimum(N, RETAINED_M)
    avoided = np.maximum(N - proposed_vars, 0)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=180)

    # (a) End-to-end runtime, direct vs proposed.
    ax = axes[0, 0]
    ax.plot(
        N,
        direct,
        marker="o",
        linewidth=2.4,
        label=f"Direct NSGA-II over all N grids (slope={fit_power(N, direct):.2f})",
    )
    ax.fill_between(N, df["direct_q25"], df["direct_q75"], alpha=0.16)
    ax.plot(
        N,
        proposed,
        marker="o",
        linewidth=2.4,
        label=f"Two-stage: screen to M={RETAINED_M} then NSGA-II (slope={fit_power(N, proposed):.2f})",
    )
    ax.fill_between(N, df["twostage_q25"], df["twostage_q75"], alpha=0.16)
    ax.fill_between(N, proposed, direct, where=direct >= proposed, alpha=0.08, color="tab:green")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Original urban grid size N")
    ax.set_ylabel("End-to-end runtime (s)")
    ax.set_title("(a) Runtime: direct search becomes expensive as N grows")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(fontsize=8, frameon=True)
    ax.annotate(
        f"{speedup[-1]:.1f}x faster",
        xy=(N[-1], proposed[-1]),
        xytext=(-82, 34),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", lw=1.2),
        fontsize=9,
        fontweight="bold",
    )

    # (b) Speedup curve. Use bars rather than a shaded line so the conclusion is
    # visible at a glance and not confused with an uncertainty band.
    ax = axes[0, 1]
    xpos = np.arange(len(N))
    err_low = speedup - df["speedup_q25"].to_numpy(float)
    err_high = df["speedup_q75"].to_numpy(float) - speedup
    bars = ax.bar(
        xpos,
        speedup,
        yerr=[err_low, err_high],
        color="tab:green",
        alpha=0.78,
        capsize=3,
        label="Median speedup with IQR",
    )
    ax.axhline(1.0, color="0.35", linestyle="--", linewidth=1.2, label="break-even")
    for rect, value in zip(bars, speedup):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + max(speedup) * 0.025,
            f"{value:.1f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{int(v/1000)}k" for v in N])
    ax.set_xlabel("Original urban grid size N")
    ax.set_ylabel("Speedup")
    ax.set_title("(b) Direct search becomes up to 30x slower")
    ax.grid(True, axis="y", alpha=0.28)
    ax.set_ylim(0, max(speedup) * 1.18)
    ax.legend(fontsize=8, frameon=True)

    # (c) Proposed framework breakdown. Stage-1 is too small to be visible as a
    # stacked runtime bar, so show it as a percentage on a secondary y-axis.
    ax = axes[1, 0]
    ax2 = ax.twinx()
    proposed_total = stage1 + stage2
    screening_share = 100 * stage1 / np.maximum(proposed_total, 1e-12)

    line_total, = ax.plot(
        xpos,
        proposed_total,
        color="tab:orange",
        marker="o",
        linewidth=2.4,
        label="Total two-stage runtime",
    )
    line_stage2, = ax.plot(
        xpos,
        stage2,
        color="tab:red",
        linestyle="--",
        marker="s",
        linewidth=1.8,
        label=f"Stage-2 NSGA-II on retained M={RETAINED_M}",
    )
    bars_share = ax2.bar(
        xpos,
        screening_share,
        width=0.46,
        color="tab:blue",
        alpha=0.28,
        label="Stage-1 screening overhead (%)",
    )
    for rect, value in zip(bars_share, screening_share):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + max(screening_share) * 0.04,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="tab:blue",
        )

    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{int(v/1000)}k" if v >= 1000 else str(int(v)) for v in N])
    ax.set_xlabel("Original urban grid size N")
    ax.set_ylabel("Two-stage runtime (s)")
    ax2.set_ylabel("Screening overhead (%)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_title("(c) Proposed runtime is dominated by fixed-M NSGA-II")
    ax.grid(True, axis="y", alpha=0.28)
    ax.set_ylim(0, max(proposed_total) * 1.35)
    ax2.set_ylim(0, max(screening_share) * 1.55)
    handles = [line_total, line_stage2, bars_share]
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, fontsize=8, frameon=True, loc="upper left")
    share_stage1 = screening_share[-1]
    ax.annotate(
        f"At N={int(N[-1]):,}, screening adds only {share_stage1:.2f}% overhead",
        xy=(xpos[-1], proposed_total[-1]),
        xytext=(-210, 28),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", lw=1.1),
        fontsize=8.5,
    )

    # (d) Search-space dimensionality reduction.
    ax = axes[1, 1]
    ax.plot(N, N, marker="o", linewidth=2.4, label="Direct NSGA-II chromosome length = N")
    ax.plot(N, proposed_vars, marker="o", linewidth=2.4, label=f"Two-stage NSGA-II chromosome length = min(N, {RETAINED_M})")
    ax.fill_between(N, proposed_vars, N, where=N >= proposed_vars, color="tab:green", alpha=0.10, label="Avoided optimization variables")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Original urban grid size N")
    ax.set_ylabel("NSGA-II decision variables")
    ax.set_title("(d) Screening decouples evolutionary search from full city size")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(fontsize=8, frameon=True)
    ax.annotate(
        f"{int(avoided[-1]):,} variables not optimized by NSGA-II",
        xy=(N[-1], proposed_vars[-1]),
        xytext=(-175, 34),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", lw=1.1),
        fontsize=8.5,
    )

    fig.suptitle("Scalability of the two-stage NSGA-II framework: direct baseline comparison", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.965])

    for ext in ["png", "svg"]:
        target = OUT_DIR / f"nsga_complexity_combined.{ext}"
        if target.exists():
            target.replace(OUT_DIR / f"nsga_complexity_combined_before_intuitive.{ext}")
    fig.savefig(OUT_DIR / "nsga_complexity_combined.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "nsga_complexity_combined.svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "direct_vs_twostage_intuitive.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "direct_vs_twostage_intuitive.svg", bbox_inches="tight")
    plt.close(fig)

    print("Wrote:")
    print(OUT_DIR / "nsga_complexity_combined.svg")
    print(OUT_DIR / "direct_vs_twostage_intuitive.svg")


if __name__ == "__main__":
    main()
