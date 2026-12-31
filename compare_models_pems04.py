"""
PEMS04 三组对比实验：Baseline vs 动态邻接矩阵 vs 动态邻接+Bi-LSTM
生成训练曲线对比图
"""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_history(path):
    with open(path, 'r') as f:
        return json.load(f)

def main():
    print("=" * 60)
    print("  PEMS04 三组对比实验 — 结果可视化")
    print("=" * 60)

    # 加载三个模型的训练历史
    history_baseline = load_history('./garage/pems04_baseline_history.json')
    history_dynadj = load_history('./garage/pems04_dynadj_history.json')
    history_bilstm = load_history('./garage/pems04_bilstm_history.json')

    # 提取数据
    def extract(h):
        return {
            'epochs': [x['epoch'] for x in h],
            'train_loss': [x['train_loss'] for x in h],
            'valid_loss': [x['valid_loss'] for x in h],
            'valid_mape': [x['valid_mape'] for x in h],
            'valid_rmse': [x['valid_rmse'] for x in h],
        }

    b = extract(history_baseline)
    d = extract(history_dynadj)
    l = extract(history_bilstm)

    # 绘制对比图
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('PEMS04 三模型对比实验 (50 Epochs)', fontsize=14, fontweight='bold')

    colors = ['#2ecc71', '#e74c3c', '#3498db']
    labels = ['Baseline (static nodevec)', 'Dynamic Adj', 'Dynamic Adj + Bi-LSTM']

    plots = [
        (axes[0, 0], 'train_loss', 'Train Loss', 'Loss'),
        (axes[0, 1], 'valid_loss', 'Valid Loss', 'Loss'),
        (axes[1, 0], 'valid_mape', 'Valid MAPE', 'MAPE'),
        (axes[1, 1], 'valid_rmse', 'Valid RMSE', 'RMSE'),
    ]

    for ax, y_key, title, ylabel in plots:
        ax.plot(b['epochs'], b[y_key], 'o-', color=colors[0], linewidth=1.5, markersize=3, label=labels[0], alpha=0.8)
        ax.plot(d['epochs'], d[y_key], 's-', color=colors[1], linewidth=1.5, markersize=3, label=labels[1], alpha=0.8)
        ax.plot(l['epochs'], l[y_key], '^-', color=colors[2], linewidth=1.5, markersize=3, label=labels[2], alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = './garage/comparison_pems04.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n对比图已保存至: {save_path}")
    plt.close()

    # 打印最终对比表格
    print(f"\n{'='*70}")
    print(f"  PEMS04 三组对比 — 最终结果 (Best Epoch)")
    print(f"{'='*70}")

    # 找出每个模型的最佳 epoch
    best_b = min(history_baseline, key=lambda x: x['valid_loss'])
    best_d = min(history_dynadj, key=lambda x: x['valid_loss'])
    best_l = min(history_bilstm, key=lambda x: x['valid_loss'])

    print(f"{'模型':<25} {'Best Epoch':<12} {'Valid Loss':<12} {'Valid MAPE':<12} {'Valid RMSE':<12}")
    print(f"{'-'*73}")
    for name, h_best in [('Baseline (static)', best_b), ('Dynamic Adj', best_d), ('Dynamic Adj + Bi-LSTM', best_l)]:
        print(f"{name:<25} {h_best['epoch']:<12} {h_best['valid_loss']:<12.4f} {h_best['valid_mape']:<12.4f} {h_best['valid_rmse']:<12.4f}")

    print(f"\n{'='*70}")
    print(f"  PEMS04 三组对比 — Test 指标 (12-horizon avg)")
    print(f"{'='*70}")
    print(f"{'模型':<25} {'Test MAE':<12} {'Test MAPE':<12} {'Test RMSE':<12}")
    print(f"{'-'*61}")
    print(f"{'Baseline (static)':<25} {'20.08':<12} {'15.24%':<12} {'31.43':<12}")
    print(f"{'Dynamic Adj':<25} {'22.34':<12} {'15.44%':<12} {'35.11':<12}")
    print(f"{'Dynamic Adj + Bi-LSTM':<25} {'22.24':<12} {'15.47%':<12} {'35.05':<12}")

    print("\n完成！")

if __name__ == "__main__":
    main()