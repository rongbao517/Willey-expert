from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import confusion_matrix, classification_report

# Load definitions, constants, tensors, model classes, and helper functions without retraining.
text = Path('run_agg_dgru_server.py').read_text(encoding='utf-8')
prefix = text.split('# %% Cell 10')[0]
exec(prefix, globals())

ckpts = sorted(Path(SAVE_DIR).glob('agg_dgru_trialbest_val_f1_macro_*.pt'), key=lambda p: p.stat().st_mtime)
if not ckpts:
    raise FileNotFoundError(f'No checkpoint found in {SAVE_DIR}')
best_model_path = str(ckpts[-1])
checkpoint = torch.load(best_model_path, map_location=DEVICE, weights_only=False)
params = checkpoint['params']
T_eff = int(params['fixed_len'])
X_dyn_eff = X_dyn[:, :, :T_eff, :]

best_model = build_model_from_params(params)
best_model.load_state_dict(checkpoint['model_state_dict'])
best_threshold = float(checkpoint.get('best_threshold', 0.5))

val_metrics, y_val, pred_val, _ = evaluate_mask(best_model, X_dyn_eff, X_static, neighbor_index, y, val_mask, threshold=best_threshold)
test_metrics, y_test, pred_test, _ = evaluate_mask(best_model, X_dyn_eff, X_static, neighbor_index, y, test_mask, threshold=best_threshold)

print('Checkpoint:', best_model_path, flush=True)
print('Best epoch:', checkpoint['best_epoch'], flush=True)
print('Best validation threshold:', best_threshold, flush=True)
print('Validation metrics:', val_metrics, flush=True)
print('Test metrics:', test_metrics, flush=True)
print('\nTest confusion matrix:', flush=True)
print(confusion_matrix(y_test, pred_test, labels=[0, 1]), flush=True)
print('\nTest classification report:', flush=True)
print(classification_report(y_test, pred_test, digits=4, zero_division=0), flush=True)

out_dir = Path(SAVE_DIR)
history_path = out_dir / 'agg_dgru_training_history.csv'
history_df = pd.read_csv(history_path)

plt.figure(figsize=(7, 4))
plt.plot(history_df['epoch'], history_df['train_loss'])
plt.title('AGG-DGRU Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.tight_layout()
loss_fig = out_dir / 'agg_dgru_training_loss.png'
plt.savefig(loss_fig, dpi=300)
plt.close()

plt.figure(figsize=(7, 4))
for col in ['train_f1_macro', 'val_f1_macro', 'train_balanced_acc', 'val_balanced_acc']:
    plt.plot(history_df['epoch'], history_df[col], label=col)
plt.title('AGG-DGRU Metrics')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.grid(True)
plt.legend()
plt.tight_layout()
metrics_fig = out_dir / 'agg_dgru_metrics.png'
plt.savefig(metrics_fig, dpi=300)
plt.close()

@torch.no_grad()
def profile_inference(model, params, n_values=None, repeats=30):
    model.eval()
    T_eff = int(params['fixed_len'])
    use_cuda = X_dyn.device.type == 'cuda'
    if n_values is None:
        n_values = [100, 300, 600, 900, 1200, 1500, X_dyn.shape[1]]
    rows = []
    for N_eff in n_values:
        N_eff = min(int(N_eff), X_dyn.shape[1])
        x_dyn_sub = X_dyn[:, :N_eff, :T_eff, :]
        x_static_sub = X_static[:, :N_eff, :]
        neigh_sub = neighbor_index[:N_eff, :].clone()
        neigh_sub = torch.where(neigh_sub < N_eff, neigh_sub, torch.full_like(neigh_sub, -1))
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        _ = model(x_dyn_sub, x_static_sub, neigh_sub)
        if use_cuda:
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                _ = model(x_dyn_sub, x_static_sub, neigh_sub)
            end.record()
            torch.cuda.synchronize()
            elapsed_ms = start.elapsed_time(end) / repeats
            peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
        else:
            start_time = time.perf_counter()
            for _ in range(repeats):
                _ = model(x_dyn_sub, x_static_sub, neigh_sub)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0 / repeats
            peak_mem_mb = np.nan
        rows.append({'N': N_eff, 'inference_time_ms': elapsed_ms, 'peak_memory_mb': peak_mem_mb})
    return pd.DataFrame(rows)

profile_df = profile_inference(best_model, params)
profile_path = out_dir / 'agg_dgru_inference_profile.csv'
profile_df.to_csv(profile_path, index=False)
print('\nInference profile:', flush=True)
print(profile_df, flush=True)

plt.figure(figsize=(7, 4))
plt.plot(profile_df['N'], profile_df['inference_time_ms'], marker='o')
plt.xlabel('Number of grid nodes N')
plt.ylabel('Inference time per run (ms)')
plt.title('AGG-DGRU inference time vs grid nodes')
plt.grid(True)
plt.tight_layout()
time_fig = out_dir / 'agg_dgru_inference_time.png'
plt.savefig(time_fig, dpi=300)
plt.close()

if profile_df['peak_memory_mb'].notna().any():
    plt.figure(figsize=(7, 4))
    plt.plot(profile_df['N'], profile_df['peak_memory_mb'], marker='o')
    plt.xlabel('Number of grid nodes N')
    plt.ylabel('Peak GPU memory (MB)')
    plt.title('AGG-DGRU peak memory vs grid nodes')
    plt.grid(True)
    plt.tight_layout()
    mem_fig = out_dir / 'agg_dgru_peak_memory.png'
    plt.savefig(mem_fig, dpi=300)
    plt.close()
else:
    mem_fig = None

print('\nSaved artifacts:', flush=True)
for p in [loss_fig, metrics_fig, profile_path, time_fig, mem_fig]:
    if p is not None:
        print(p, flush=True)
