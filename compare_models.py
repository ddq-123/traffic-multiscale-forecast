"""
对比实验脚本：原版模型 vs 改进动态邻接矩阵模型
各训练 5 epoch，生成训练曲线对比图
"""
import subprocess
import json
import sys
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---- 配置 ----
DATA = "data/PEMS08"
ADJDATA = "data/adj_mx_pems08.pkl"
ADJTYPE = "doubletransition"
NUM_NODES = 170
EPOCHS = 5
DEVICE = "cpu"
PYTHON = sys.executable  # 使用当前 Python 解释器

# 两个实验的保存路径
SAVE_BASELINE = "./garage/pems08_baseline"
SAVE_IMPROVED = "./garage/pems08_improved"


def run_training(save_path, use_dynamic_adj, label):
    """运行训练并返回 history 数据"""
    cmd = [
        PYTHON, "train.py",
        "--data", DATA,
        "--adjdata", ADJDATA,
        "--adjtype", ADJTYPE,
        "--num_nodes", str(NUM_NODES),
        "--gcn_bool",
        "--addaptadj",
        "--randomadj",
        "--aptonly",
        "--save", save_path,
        "--epochs", str(EPOCHS),
        "--device", DEVICE,
    ]
    if use_dynamic_adj:
        cmd.append("--use_dynamic_adj")

    print(f"\n{'='*60}")
    print(f"  训练: {label}")
    print(f"  命令: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)), check=True)

    # 读取训练历史
    history_path = save_path + "_history.json"
    with open(history_path, 'r') as f:
        history = json.load(f)
    return history


def plot_comparison(history_baseline, history_improved, save_fig):
    """绘制对比图"""
    epochs_b = [h['epoch'] for h in history_baseline]
    epochs_i = [h['epoch'] for h in history_improved]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle('Graph-WaveNet 动态邻接矩阵改进对比 (PEMS08)', fontsize=14, fontweight='bold')

    plots = [
        (axes[0, 0], 'train_loss', '训练损失', 'Loss'),
        (axes[0, 1], 'valid_loss', '验证损失', 'Loss'),
        (axes[1, 0], 'valid_mape', '验证 MAPE', 'MAPE'),
        (axes[1, 1], 'valid_rmse', '验证 RMSE', 'RMSE'),
    ]
    for ax, y_key, title, ylabel in plots:
        ax.plot(epochs_b, [h[y_key] for h in history_baseline],
                'o-', color='#3498db', linewidth=2, markersize=6, label='Baseline (nodevec)')
        ax.plot(epochs_i, [h[y_key] for h in history_improved],
                's-', color='#e74c3c', linewidth=2, markersize=6, label='Improved (static+dynamic+distance)')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_fig, dpi=150, bbox_inches='tight')
    print(f"\n对比图已保存至: {save_fig}")
    plt.close()


def main():
    print("=" * 60)
    print("  动态邻接矩阵改进 — 对比实验")
    print(f"  数据集: PEMS08 | Epochs: {EPOCHS} | Device: {DEVICE}")
    print("=" * 60)

    # 1. 训练 Baseline（原版纯 nodevec）
    history_baseline = run_training(SAVE_BASELINE, use_dynamic_adj=False,
                                    label="Baseline (原版 nodevec 静态邻接矩阵)")

    # 2. 训练 Improved（静态基座 + 距离先验 + 输入依赖动态修正）
    history_improved = run_training(SAVE_IMPROVED, use_dynamic_adj=True,
                                    label="Improved (静态基座 + 距离先验 + 动态修正)")

    # 3. 打印对比
    print(f"\n{'='*60}")
    print(f"  最终对比 (Epoch {EPOCHS})")
    print(f"{'='*60}")
    b = history_baseline[-1]
    i = history_improved[-1]
    print(f"{'指标':<15} {'Baseline':<15} {'Improved':<15} {'改善':<10}")
    print(f"{'-'*55}")
    for key, name in [('valid_loss', 'Valid Loss'), ('valid_mape', 'Valid MAPE'),
                       ('valid_rmse', 'Valid RMSE'), ('train_loss', 'Train Loss')]:
        diff = b[key] - i[key]
        pct = diff / b[key] * 100 if b[key] != 0 else 0
        arrow = "↓" if diff > 0 else "↑"
        print(f"{name:<15} {b[key]:<15.4f} {i[key]:<15.4f} {arrow} {abs(pct):.2f}%")

    # 4. 画对比图
    plot_comparison(history_baseline, history_improved,
                    save_fig="./garage/comparison_pems08.png")

    print("\n完成！")


if __name__ == "__main__":
    main()