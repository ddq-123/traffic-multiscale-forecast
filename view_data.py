"""查看训练/验证/测试集数据格式"""
import numpy as np
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='PEMS04', choices=['PEMS04', 'PEMS08', 'METR-LA'])
parser.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'])
parser.add_argument('--sample', type=int, default=0, help='查看第几个样本，默认第0个')
parser.add_argument('--nodes', type=int, default=3, help='显示前几个节点')
args = parser.parse_args()

path = f'data/{args.dataset}/{args.split}.npz'
d = np.load(path)
x, y = d['x'], d['y']

print(f'{"=" * 60}')
print(f'数据集: {args.dataset} / {args.split}')
print(f'{"=" * 60}')
print(f'x 形状: {x.shape}  → (样本数={x.shape[0]}, 输入步={x.shape[1]}, 节点={x.shape[2]}, 特征={x.shape[3]})')
print(f'y 形状: {y.shape}  → (样本数={y.shape[0]}, 预测步={y.shape[1]}, 节点={y.shape[2]}, 特征={y.shape[3]})')
print(f'特征含义: 维度0=车流量, 维度1=归一化时间戳')
print()

# 获取指定样本
s = args.sample
xx = x[s]
yy = y[s]
n = args.nodes

print(f'--- 样本 #{s} 输入 (过去12步) ---')
print(f'{"步":>4s}', end='')
for ni in range(n):
    print(f'{"节点" + str(ni):>12s}', end='')
print()
for t in range(12):
    print(f'{t+1:>4d}', end='')
    for ni in range(n):
        print(f'{xx[t, ni, 0]:>12.1f}', end='')
    print()

print()
print(f'--- 样本 #{s} 标签 (未来12步, 真实值) ---')
print(f'{"步":>4s}', end='')
for ni in range(n):
    print(f'{"节点" + str(ni):>12s}', end='')
print()
for t in range(12):
    print(f'{t+1:>4d}', end='')
    for ni in range(n):
        print(f'{yy[t, ni, 0]:>12.1f}', end='')
    print()

print()
print(f'时间特征 (前3个节点, 前3步):')
print(xx[:3, :n, 1])