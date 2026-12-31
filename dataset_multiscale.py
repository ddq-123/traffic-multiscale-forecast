"""
跨尺度数据集：读取 prepare_multiscale.py 生成的 .npy 分片，按需切片返回三路窗口。

样本张量布局（磁盘）：
    x_h  (n, T, N, C)          小时尺度窗口，最近 T 个时间步
    x_d  (n, D, T, N, C)       d 尺度窗口，D 段「前 k 天同一时段」
    x_w  (n, W, T, N, C)       w 尺度窗口，W 段「前 k 周同一星期同一时段」
    y    (n, H, N, C)          未来 H 步标签
    t    (n,)                  样本锚点时间步（全局下标）

返回给模型时统一转成 (C, N, T) / (D, C, N, T) / (W, C, N, T)，与原版 Graph WaveNet 的 (B, C, N, T) 约定一致。
"""
import json
import os

import numpy as np

from util import StandardScaler

STEPS_PER_DAY = 288     # 5 分钟粒度：一天 288 步
STEPS_PER_WEEK = 2016   # 一周 7 * 288 步


def load_meta(out_dir):
    with open(os.path.join(out_dir, 'meta.json'), 'r', encoding='utf-8') as f:
        return json.load(f)


def load_scaler(out_dir):
    meta = load_meta(out_dir)
    return StandardScaler(mean=meta['scaler']['mean'], std=meta['scaler']['std'])


class MultiscaleDataset:
    """按 split 读取三路窗口，默认 memmap 方式避免一次性载入内存。"""

    def __init__(self, out_dir, split, mmap=True):
        if split not in ('train', 'val', 'test'):
            raise ValueError('split 必须是 train/val/test')
        self.out_dir = out_dir
        self.split = split
        self.meta = load_meta(out_dir)
        self.seq_len = self.meta['seq_len']
        self.pred_len = self.meta['pred_len']
        self.day_lag = self.meta['day_lag']
        self.week_lag = self.meta['week_lag']
        self.num_nodes = self.meta['num_nodes']

        mode = 'r' if mmap else None
        self.x_h = np.load(os.path.join(out_dir, split + '_x_h.npy'), mmap_mode=mode)
        self.x_d = np.load(os.path.join(out_dir, split + '_x_d.npy'), mmap_mode=mode)
        self.x_w = np.load(os.path.join(out_dir, split + '_x_w.npy'), mmap_mode=mode)
        self.y = np.load(os.path.join(out_dir, split + '_y.npy'), mmap_mode=mode)
        self.t = np.load(os.path.join(out_dir, split + '_t.npy'), mmap_mode=mode)

    def __len__(self):
        return self.x_h.shape[0]

    def __getitem__(self, i):
        # (T, N, C) -> (C, N, T)
        x_h = np.ascontiguousarray(self.x_h[i].transpose(2, 1, 0))
        # (D, T, N, C) -> (D, C, N, T)
        x_d = np.ascontiguousarray(self.x_d[i].transpose(0, 3, 2, 1))
        x_w = np.ascontiguousarray(self.x_w[i].transpose(0, 3, 2, 1))
        y = np.ascontiguousarray(self.y[i].transpose(2, 1, 0))
        return x_h, x_d, x_w, y

    def anchor_time(self, i):
        return int(self.t[i])


class MultiscaleLoader:
    """与 util.DataLoader 接口一致：shuffle() + get_iterator()。"""

    def __init__(self, dataset, batch_size, shuffle=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_batch = int(len(dataset) // batch_size)
        self.order = np.arange(len(dataset))
        if shuffle:
            self.shuffle()

    def shuffle(self):
        self.order = np.random.permutation(len(self.dataset))

    def get_iterator(self):
        for b in range(self.num_batch):
            idx = self.order[b * self.batch_size:(b + 1) * self.batch_size]
            batch = [self.dataset[i] for i in idx]
            x_h = np.stack([x[0] for x in batch])
            x_d = np.stack([x[1] for x in batch])
            x_w = np.stack([x[2] for x in batch])
            y = np.stack([x[3] for x in batch])
            yield x_h, x_d, x_w, y


def load_multiscale_dataset(out_dir, batch_size, shuffle_train=True):
    data = {}
    for split in ('train', 'val', 'test'):
        data[split + '_ds'] = MultiscaleDataset(out_dir, split)
    data['train_loader'] = MultiscaleLoader(data['train_ds'], batch_size, shuffle=shuffle_train)
    data['val_loader'] = MultiscaleLoader(data['val_ds'], batch_size)
    data['test_loader'] = MultiscaleLoader(data['test_ds'], batch_size)
    data['scaler'] = load_scaler(out_dir)
    data['meta'] = load_meta(out_dir)
    return data
