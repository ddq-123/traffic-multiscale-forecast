import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

alphas = [0.5, 0.7, 0.9]
histories = {}

for a in alphas:
    filename = f"garage/pems04_alpha{str(a).replace('.', '')}_history.json"
    with open(filename, 'r') as f:
        histories[a] = json.load(f)
    losses = [h['valid_loss'] for h in histories[a]]
    best_ep = min(histories[a], key=lambda h: h['valid_loss'])['epoch']
    print(f"alpha={a}: {len(histories[a])} epochs, best valid_loss={min(losses):.4f} at epoch {best_ep}")

# Test results (from test_alpha.py)
test_results = {
    0.5: {"MAE": 21.92, "MAPE": 15.43, "RMSE": 34.61},
    0.7: {"MAE": 21.86, "MAPE": 15.46, "RMSE": 34.56},
    0.9: {"MAE": 21.97, "MAPE": 15.68, "RMSE": 34.75},
}

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# ---- Left: Valid Loss curves ----
ax = axes[0]
colors = {0.5: '#2196F3', 0.7: '#4CAF50', 0.9: '#FF9800'}
for a in alphas:
    epochs = [h['epoch'] for h in histories[a]]
    valid_loss = [h['valid_loss'] for h in histories[a]]
    ax.plot(epochs, valid_loss, color=colors[a], linewidth=1.5, label=f'alpha={a}', alpha=0.9)
    best_idx = min(range(len(valid_loss)), key=lambda i: valid_loss[i])
    ax.scatter(epochs[best_idx], valid_loss[best_idx], color=colors[a], s=60, zorder=5, edgecolors='white', linewidth=1)
    ax.annotate(f'{valid_loss[best_idx]:.2f}', (epochs[best_idx], valid_loss[best_idx]),
                textcoords="offset points", xytext=(0, -15), ha='center', fontsize=8, color=colors[a])

ax.set_xlabel('Epoch')
ax.set_ylabel('Valid Loss')
ax.set_title('PEMS04 Alpha Comparison - Valid Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# ---- Right: Test metrics bar chart ----
ax = axes[1]
x = range(len(alphas))
width = 0.25
bar_colors = ['#2196F3', '#4CAF50', '#FF9800']

for i, metric in enumerate(['MAE', 'MAPE', 'RMSE']):
    values = [test_results[a][metric] for a in alphas]
    bars = ax.bar([p + i*width for p in x], values, width, label=metric, color=bar_colors[i], alpha=0.85)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15, f'{val:.2f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_xlabel('Alpha')
ax.set_ylabel('Value')
ax.set_title('PEMS04 Alpha Tuning - Test Metrics')
ax.set_xticks([p + width for p in x])
ax.set_xticklabels([f'alpha={a}' for a in alphas])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('garage/comparison_alpha_pems04.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nChart saved: garage/comparison_alpha_pems04.png")

print("\n=== Alpha Tuning Summary ===")
print(f"{'Alpha':<8} {'Test MAE':<12} {'Test MAPE':<12} {'Test RMSE':<12} {'Best Valid Loss':<16}")
print("-" * 60)
for a in alphas:
    best_vl = min(h['valid_loss'] for h in histories[a])
    best_ep = min(histories[a], key=lambda h: h['valid_loss'])['epoch']
    print(f"a={a:<6} {test_results[a]['MAE']:<12.2f} {test_results[a]['MAPE']:<12.2f}% {test_results[a]['RMSE']:<12.2f} {best_vl:<16.2f} (epoch {best_ep})")