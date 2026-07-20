# What's in this folder

This is a curated upload of the Shanghai UAM vertiport-siting + fleet-simulation
project's final pipeline: code + result summaries, **not** the raw multi-GB
intermediates (route-assignment tables, npz windows, model checkpoints) that
live only on the original compute environment.

- `README.md` -- project overview, pipeline stages, pointers.
- `MANIFEST.md` -- authoritative record of the frozen results (equilibrium
  trajectories, robustness checks, final 3-layout comparison and conclusion).
- `scripts/` -- full pipeline code.
- `figures/` -- convergence plots for the 3-layout comparison.
- `results/final_layouts/` -- the 3 final candidate site-layout CSVs.
- `results/equilibrium_trajectories/` -- per-iteration D_t/W_t/R_t trajectory
  CSVs for every closed-loop run behind MANIFEST.md's tables.
- `results/oracle_main_baseline/` -- the oracle main-baseline run summaries
  (fleet=7500, κ_w=1.5) underlying the frozen D*/W*/R* figures.

Large raw intermediates (route-assignment CSVs ~470MB each, per-bucket OD
tables, `.npz` training windows, model `.pt` checkpoints) were intentionally
excluded from this upload -- they remain only in the original working
directory (`/home/b5by/zhirong.b5by/work/shanghai_new`), not in git.
