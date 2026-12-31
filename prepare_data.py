"""
数据预处理脚本:
1. distance.csv → adj_mx_pems04.pkl (PEMS04 邻接矩阵)
2. pems04.npz / pems08.npz 原始数据 → train/val/test .npz
"""
import numpy as np
import pandas as pd
import pickle
import os
import argparse
from scipy.sparse import coo_matrix

# ============================================================
# Part 1: 构建邻接矩阵
# ============================================================
def build_adj_mx_from_distance_csv(csv_path, output_pkl, sigma2=0.1, epsilon=0.5):
    """
    从 distance.csv (from, to, cost 格式) 构建邻接矩阵
    使用高斯核: w = exp(-dist² / sigma²), 保留 w >= epsilon 的边
    """
    df = pd.read_csv(csv_path)
    num_nodes = max(df['from'].max(), df['to'].max()) + 1
    print(f"节点数: {num_nodes}")

    # 构建距离矩阵
    dist_matrix = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for _, row in df.iterrows():
        dist_matrix[int(row['from']), int(row['to'])] = row['cost']
        # 无向图: 对称
        dist_matrix[int(row['to']), int(row['from'])] = row['cost']

    # 高斯核转换距离为权重
    # 先计算距离的标准差作为 sigma
    std = dist_matrix[dist_matrix > 0].std()
    sigma2_val = (std ** 2) * 10  # 使用距离方差的10倍作为 sigma²
    print(f"距离标准差: {std:.2f}, sigma²: {sigma2_val:.2f}")

    adj_mx = np.exp(-dist_matrix ** 2 / sigma2_val)
    adj_mx[adj_mx < epsilon] = 0  # 截断小权重

    # 自环设为1
    np.fill_diagonal(adj_mx, 1.0)

    print(f"邻接矩阵 shape: {adj_mx.shape}, 非零边数: {(adj_mx > 0).sum()}")
    print(f"权重范围: [{adj_mx[adj_mx > 0].min():.4f}, {adj_mx[adj_mx > 0].max():.4f}]")

    # sensor_ids 和 sensor_id_to_ind
    sensor_ids = [str(i) for i in range(num_nodes)]
    sensor_id_to_ind = {str(i): i for i in range(num_nodes)}

    with open(output_pkl, 'wb') as f:
        pickle.dump((sensor_ids, sensor_id_to_ind, adj_mx), f)
    print(f"已保存: {output_pkl}")


# ============================================================
# Part 2: .npz 原始数据 → train/val/test .npz
# ============================================================
def generate_train_val_test_from_npz(npz_path, output_dir, seq_length_x=12, seq_length_y=12,
                                     train_ratio=0.7, val_ratio=0.1, test_ratio=0.2):
    """
    从原始 .npz (shape: [time_steps, num_nodes, features]) 生成训练/验证/测试数据
    特征: [flow, occupy, speed] → 使用 flow 作为主特征 + time_in_day 作为辅助特征
    """
    data = np.load(npz_path)['data']
    num_samples, num_nodes, num_features = data.shape
    print(f"\n原始数据: {npz_path}")
    print(f"  shape: {data.shape}, 时间步: {num_samples}, 节点: {num_nodes}, 特征: {num_features}")

    # 使用第0列 (flow) 作为主特征
    flow_data = data[:, :, 0]  # [time_steps, num_nodes]

    # 构建时间特征: time_in_day (0.0 ~ 1.0)
    time_ind = np.arange(num_samples) / num_samples
    time_in_day = np.tile(time_ind.reshape(-1, 1, 1), [1, num_nodes, 1])  # [T, N, 1]

    # 组合: [flow, time_in_day]
    flow_data_expanded = flow_data.reshape(num_samples, num_nodes, 1)
    combined = np.concatenate([flow_data_expanded, time_in_day], axis=-1)  # [T, N, 2]

    # 生成 seq2seq 样本
    x_offsets = np.sort(np.concatenate((np.arange(-(seq_length_x - 1), 1, 1),)))
    y_offsets = np.sort(np.arange(1, seq_length_y + 1, 1))

    min_t = abs(min(x_offsets))
    max_t = abs(num_samples - abs(max(y_offsets)))

    x_list, y_list = [], []
    for t in range(min_t, max_t):
        x_list.append(combined[t + x_offsets, ...])
        y_list.append(combined[t + y_offsets, ...])

    x = np.stack(x_list, axis=0)  # [samples, seq_length_x, num_nodes, 2]
    y = np.stack(y_list, axis=0)  # [samples, seq_length_y, num_nodes, 2]

    print(f"  生成样本数: {x.shape[0]}")
    print(f"  x shape: {x.shape}, y shape: {y.shape}")

    # 划分 train/val/test
    num_samples_total = x.shape[0]
    num_train = int(num_samples_total * train_ratio)
    num_val = int(num_samples_total * val_ratio)
    num_test = num_samples_total - num_train - num_val

    os.makedirs(output_dir, exist_ok=True)

    splits = {
        'train': (x[:num_train], y[:num_train]),
        'val': (x[num_train:num_train + num_val], y[num_train:num_train + num_val]),
        'test': (x[-num_test:], y[-num_test:]),
    }

    for cat, (x_cat, y_cat) in splits.items():
        filepath = os.path.join(output_dir, f'{cat}.npz')
        np.savez_compressed(filepath, x=x_cat, y=y_cat)
        print(f"  {cat}: x {x_cat.shape}, y {y_cat.shape} → {filepath}")

    print(f"数据已保存到: {output_dir}")


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', type=str, choices=['adj', 'data', 'all'], default='all',
                        help='adj: 只构建邻接矩阵; data: 只处理原始数据; all: 全部')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data')

    if args.action in ['adj', 'all']:
        print("=" * 50)
        print("Step 1: 构建 PEMS04 邻接矩阵")
        print("=" * 50)
        build_adj_mx_from_distance_csv(
            csv_path=os.path.join(data_dir, 'distance.csv'),
            output_pkl=os.path.join(data_dir, 'adj_mx_pems04.pkl'),
        )

    if args.action in ['data', 'all']:
        print("\n" + "=" * 50)
        print("Step 2: 预处理 PEMS04 原始数据")
        print("=" * 50)
        generate_train_val_test_from_npz(
            npz_path=os.path.join(data_dir, 'pems04.npz'),
            output_dir=os.path.join(data_dir, 'PEMS04'),
        )

        print("\n" + "=" * 50)
        print("Step 3: 预处理 PEMS08 原始数据")
        print("=" * 50)
        generate_train_val_test_from_npz(
            npz_path=os.path.join(data_dir, 'pems08.npz'),
            output_dir=os.path.join(data_dir, 'PEMS08'),
        )

    print("\n全部完成!")