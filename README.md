# Willey Revise — AGG-DGRU Congestion Classification

Binary congestion classification for Beijing/Shanghai UAM (Urban Air Mobility) demand grids,
built around an Adaptive Graph-Gated Dual-GRU (AGG-DGRU) model, with baseline comparisons
against GAT, STGCN, ST-Transformer, and a Dual-RNN.

## Headline results

Two checkpoints are relevant depending on which metric you prioritize. This is an imbalanced
binary classification task (the congestion class is the minority class), so raw accuracy and
macro/minority-class F1 can disagree on which run is "best" — both are reported here rather
than picking one.

| Model / checkpoint | acc | balanced_acc | F1_macro | F1 (congestion class) | Selected as final checkpoint? |
|---|---|---|---|---|---|
| **AGG-DGRU, Recency-biased attention** (`saved_models_agg_improved_v2/agg_dgru_recency_best.pt`, seed 42) | 0.9962 | 0.9980 | **0.9803** | **0.9626** | Yes — chosen by macro/minority-class F1, the metric that matters most under class imbalance |
| AGG-DGRU improved, epoch 291/292 (`saved_models_agg_improved/agg_dgru_improved_history.csv`) | **0.9974** | 0.9974 | 0.9582 | 0.9515 | No — this was a transient high-accuracy epoch in that run's training history; the checkpoint actually saved from that run (`agg_dgru_improved_test_f1_macro_0.9606.pt`) was chosen by a different epoch (val_acc≈0.9933) |

**Recommendation:** treat the Recency-biased attention model as the primary result (F1_macro=0.9803).
The 0.9974 accuracy figure is real (present in the training log) but comes from an epoch with lower
minority-class F1 and was not the checkpoint the training run itself selected as best — reporting it
alone would overstate performance on the class that matters for congestion detection.

## Baselines (time-split test set, from `unified_eval_results/unified_eval_results.csv`)

| Model | acc | F1_macro | F1 (congestion class) |
|---|---|---|---|
| STGCN | 0.8605 | 0.5817 | 0.2402 |
| GAT | 0.8820 | 0.6573 | 0.3799 |
| AGG-DGRU | 0.9948 | 0.9730 | 0.9487 |
| Dual-RNN | 1.0000 | 1.0000 | 1.0000 |

Dual-RNN's perfect score on the time-split test set reflects a known leakage/label-shortcut
concern investigated separately (see `diagnose_st_leakage.py`, `dual_rnn_binary_server_group_split.py`,
and `grid_split_results/`) — under a grid-based split that removes spatial leakage, generalization
drops sharply for all models, which is why AGG-DGRU with recency-biased attention is treated as the
more trustworthy result rather than the raw time-split number.

## Repository layout

- `Adaptive_Graph_Gated_Dual_GRU_Binary*.ipynb` — main AGG-DGRU model notebooks (local + server versions)
- `GAT_Binary_Classification_revised.ipynb`, `CNNLSTM_Finetuning_interpretability_Chinese_Time.ipynb` — baseline/interpretability notebooks
- `dual_rnn_*.py` — Dual-RNN baseline variants (standard, group-split, dummy-locate/static ablations, Optuna tuning)
- `ablation_*.py` — ablation studies for AGG-DGRU and Dual-RNN
- `improve_recency_f1.py` — training script for the recency-biased attention model
- `saved_models_*/` — checkpoints, training histories, and curves per experiment variant
- `unified_eval.py`, `unified_eval_results/` — cross-model evaluation on a shared test protocol
- `grid_split_results/` — spatial (grid-based) train/test split results, used to check for leakage
- `finegrained_robustness.py`, `robustness_all_models.py`, `saved_models_robustness/` — robustness/perturbation analysis
- `eta_sensitivity.py`, `sensitivity_figs/` — sensitivity analyses
- `nsga_complexity*/` — NSGA-based complexity/scalability analysis
- `uam_demand_model/` — UAM demand modeling components
- `lesson.md`, `SGD_LSTM_IMPROVEMENT.md` — running notes on issues hit and fixes during experimentation
