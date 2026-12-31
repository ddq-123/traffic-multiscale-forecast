"""
跨尺度数据预处理：清洗 → z-score → h/d/w 三路滑动窗口切片 → 合法性过滤 → 落盘。

用法示例：
    py -3.11 prepare_multiscale.py --dataset PEMS08 --day_lag 3 --week_lag 1

输出目录（默认 data/<dataset>_MS）：
    {split}_x_h.npy  (n, T, N, C)        小时尺度：最近 T 步
    {split}_x_d.npy  (n, D, T, N, C)     天尺度：前 k 天同一时段，k = 1..D
    {split}_x_w.npy  (n, W, T, N, C)     周尺度：前 k 周同一星期同一时段，k = 1..W
    {split}_y.npy    (n, H, N, C)        标签
    {split}_t.npy    (n,)                样本锚点时间步
    meta.json                            切片规则、划分、丢弃统计、归一化参数
"""
import argparse
import json
import os

import numpy as np

STEPS_PER_DAY = 288
STEPS_PER_WEEK = 2016


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='PEMS08', choices=['PEMS04', 'PEMS08'])
    p.add_argument('--raw', type=str, default=None, help='原始 npz 路径，默认 data/<dataset 小写>.npz')
    p.add_argument('--out', type=str, default=None, help='输出目录，默认 data/<dataset>_MS')
    p.add_argument('--seq_len', type=int, default=12, help='窗口长度 T（12 = 1 小时）')
    p.add_argument('--pred_len', type=int, default=12, help='预测步数 H')
    p.add_argument('--day_lag', type=int, default=3, help='天尺度取前 D 天同一时段')
    p.add_argument('--week_lag', type=int, default=1, help='周尺度取前 W 周同一星期同一时段')
    p.add_argument('--missing_thr', type=float, default=0.05, help='窗口缺失率阈值，超过则丢弃该样本')
    p.add_argument('--time_feat', type=str, default='tod', choices=['tod', 'tod_dow'],
                   help='时间特征通道：tod=日内时刻；tod_dow=日内时刻+星期')
    p.add_argument('--no_fill', action='store_true', help='关闭缺失值插补（仅统计并丢弃超阈值样本）')
    p.add_argument('--train_ratio', type=float, default=0.7)
    p.add_argument('--val_ratio', type=float, default=0.1)
    p.add_argument('--max_samples', type=int, default=0, help='>0 时只保留前若干合法样本，用于冒烟测试')
    return p.parse_args()


def _ffill_2d(a):
    """沿时间维前向填充（a 中以 NaN 表示缺失）。"""
    idx = np.where(np.isnan(a), 0, np.arange(a.shape[0])[:, None]).astype(np.int64)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return a[idx, np.arange(a.shape[1])[None, :]]


def clean_series(flow, do_fill=True):
    """清洗：把 flow<=0 视为异常/缺失，前向+后向填充。

    返回 (filled, invalid_mask, stats)。invalid_mask 用于后续缺失率统计。
    """
    invalid = ~np.isfinite(flow) | (flow <= 0)
    stats = {'invalid_values': int(invalid.sum()), 'invalid_ratio': float(invalid.mean())}
    work = flow.astype(np.float32).copy()
    work[invalid] = np.nan
    if do_fill:
        work = _ffill_2d(work)
        work = _ffill_2d(work[::-1])[::-1]   # 反向再填一次，处理序列开头的缺失
        remaining = int(np.isnan(work).sum())
        stats['filled_values'] = stats['invalid_values'] - remaining
        stats['unfilled_values'] = remaining
        work = np.nan_to_num(work, nan=0.0)
    else:
        work = np.nan_to_num(work, nan=0.0)
        stats['filled_values'] = 0
        stats['unfilled_values'] = stats['invalid_values']
    return work, invalid, stats


def build_feature_series(flow_filled, mean, std, time_feat):
    """(T, N) → (T, N, C)：流量 z-score + 时间特征。"""
    n_steps, num_nodes = flow_filled.shape
    flow_norm = (flow_filled - mean) / std
    tod = (np.arange(n_steps) % STEPS_PER_DAY).astype(np.float32) / STEPS_PER_DAY
    tod = np.repeat(tod[:, None], num_nodes, axis=1)
    feats = [flow_norm.astype(np.float32)[..., None], tod[..., None]]
    if time_feat == 'tod_dow':
        dow = ((np.arange(n_steps) // STEPS_PER_DAY) % 7).astype(np.float32) / 7.0
        dow = np.repeat(dow[:, None], num_nodes, axis=1)
        feats.append(dow[..., None])
    return np.concatenate(feats, axis=-1)


def window_missing(invalid, start, end):
    """窗口 [start, end) 内的缺失率（按节点-时刻计数）。"""
    return float(invalid[start:end].mean())


def collect_anchors(invalid, num_steps, args):
    """遍历锚点时间步，返回合法锚点与丢弃统计。"""
    T, H, D, W = args.seq_len, args.pred_len, args.day_lag, args.week_lag
    start_t = STEPS_PER_WEEK * W + T - 1
    end_t = num_steps - H - 1
    total = max(0, end_t - start_t + 1)

    anchors = []
    drop_missing = 0
    for t in range(start_t, end_t + 1):
        windows = [(t - T + 1, t + 1), (t + 1, t + 1 + H)]
        for k in range(1, D + 1):
            windows.append((t - STEPS_PER_DAY * k - T + 1, t - STEPS_PER_DAY * k + 1))
        for k in range(1, W + 1):
            windows.append((t - STEPS_PER_WEEK * k - T + 1, t - STEPS_PER_WEEK * k + 1))
        worst = max(window_missing(invalid, a, b) for a, b in windows)
        if worst > args.missing_thr:
            drop_missing += 1
            continue
        anchors.append(t)

    stats = {
        'candidate_anchors': total,
        # 预热期：周窗口回看需要 STEPS_PER_WEEK*W 步，序列尾部不足 H 步也无法取标签
        'dropped_by_warmup': max(0, start_t) + H,
        'dropped_by_missing': drop_missing,
        'valid_anchors': len(anchors),
    }
    return np.asarray(anchors, dtype=np.int64), stats


def open_mm(path, shape):
    return np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=shape)


def write_split(series, y_series, anchors, indices, out_dir, split, args):
    """把指定锚点集合写成该 split 的张量文件。y 存原始量纲（未归一化），与基线评测口径一致。"""
    T, H, D, W = args.seq_len, args.pred_len, args.day_lag, args.week_lag
    n, num_nodes, num_feat = len(indices), series.shape[1], series.shape[2]
    x_h = open_mm(os.path.join(out_dir, split + '_x_h.npy'), (n, T, num_nodes, num_feat))
    x_d = open_mm(os.path.join(out_dir, split + '_x_d.npy'), (n, D, T, num_nodes, num_feat))
    x_w = open_mm(os.path.join(out_dir, split + '_x_w.npy'), (n, W, T, num_nodes, num_feat))
    y = open_mm(os.path.join(out_dir, split + '_y.npy'), (n, H, num_nodes, 1))
    for row, i in enumerate(indices):
        t = anchors[i]
        x_h[row] = series[t - T + 1:t + 1]
        for k in range(1, D + 1):
            x_d[row, k - 1] = series[t - STEPS_PER_DAY * k - T + 1:t - STEPS_PER_DAY * k + 1]
        for k in range(1, W + 1):
            x_w[row, k - 1] = series[t - STEPS_PER_WEEK * k - T + 1:t - STEPS_PER_WEEK * k + 1]
        y[row] = y_series[t + 1:t + 1 + H]
    for arr in (x_h, x_d, x_w, y):
        arr.flush()
    del x_h, x_d, x_w, y
    np.save(os.path.join(out_dir, split + '_t.npy'), anchors[indices].astype(np.int32))
    return n


def verify(series, flow_filled, out_dir, args):
    """回读训练集首样本：校验形状、偏移对齐、归一化可逆。"""
    meta = json.load(open(os.path.join(out_dir, 'meta.json'), 'r', encoding='utf-8'))
    T, H = meta['seq_len'], meta['pred_len']
    x_h = np.load(os.path.join(out_dir, 'train_x_h.npy'), mmap_mode='r')
    x_d = np.load(os.path.join(out_dir, 'train_x_d.npy'), mmap_mode='r')
    x_w = np.load(os.path.join(out_dir, 'train_x_w.npy'), mmap_mode='r')
    y = np.load(os.path.join(out_dir, 'train_y.npy'), mmap_mode='r')
    t = np.load(os.path.join(out_dir, 'train_t.npy'))
    t0 = int(t[0])

    # 1) 天/周窗口必须等于序列在对应偏移处的内容
    assert np.allclose(x_d[0, 0], series[t0 - STEPS_PER_DAY - T + 1:t0 - STEPS_PER_DAY + 1]), '天尺度窗口偏移错误'
    assert np.allclose(x_w[0, 0], series[t0 - STEPS_PER_WEEK - T + 1:t0 - STEPS_PER_WEEK + 1]), '周尺度窗口偏移错误'
    # 标签为原始量纲（未归一化）
    assert np.allclose(y[0, :, :, 0], flow_filled[t0 + 1:t0 + 1 + H], atol=1e-2), '标签窗口偏移或量纲错误'

    # 2) 小时尺度首通道反归一化后应回到清洗后的原始流量
    mean, std = meta['scaler']['mean'], meta['scaler']['std']
    back = x_h[0, :, :, 0] * std + mean
    assert np.allclose(back, flow_filled[t0 - T + 1:t0 + 1], atol=1e-2), '归一化不可逆'

    # 3) 时间特征通道取值范围
    tod = x_w[0, 0, :, 0, 1]
    assert tod.min() >= 0.0 and tod.max() <= 1.0, '时间特征越界'

    return {
        'x_h': list(x_h.shape), 'x_d': list(x_d.shape),
        'x_w': list(x_w.shape), 'y': list(y.shape),
        'first_anchor': t0,
    }


def main():
    args = parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    raw_path = args.raw or os.path.join(base, 'data', args.dataset.lower() + '.npz')
    out_dir = args.out or os.path.join(base, 'data', args.dataset + '_MS')
    os.makedirs(out_dir, exist_ok=True)

    raw = np.load(raw_path)['data']          # (T, N, 3): flow, occupy, speed
    flow = raw[:, :, 0].astype(np.float32)
    num_steps, num_nodes = flow.shape
    print(f'[原始数据] {raw_path}  shape={raw.shape}  步数={num_steps}  节点={num_nodes}')

    filled, invalid, clean_stats = clean_series(flow, do_fill=not args.no_fill)
    print(f"[清洗] 异常/缺失值 {clean_stats['invalid_values']} 个，占比 {clean_stats['invalid_ratio']*100:.3f}%")

    # z-score 参数仅在训练时段统计，避免标签泄漏
    n_train_steps = int(num_steps * args.train_ratio)
    train_flow = filled[:n_train_steps]
    mean = float(train_flow.mean())
    std = float(train_flow.std())
    print(f'[归一化] train 时段 mean={mean:.4f}  std={std:.4f}')

    series = build_feature_series(filled, mean, std, args.time_feat)
    y_series = filled[..., None].astype(np.float32)   # 标签保持原始量纲
    anchors, drop_stats = collect_anchors(invalid, num_steps, args)
    print(f"[切片] 候选锚点 {drop_stats['candidate_anchors']}，"
          f"缺失率超阈值丢弃 {drop_stats['dropped_by_missing']}，合法 {len(anchors)}")
    if len(anchors) == 0:
        raise RuntimeError('没有合法样本，检查 --week_lag / --missing_thr 设置')
    if args.max_samples > 0:
        anchors = anchors[:args.max_samples]
        print(f'[冒烟] 仅保留前 {len(anchors)} 个样本')

    n = len(anchors)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)
    splits = {'train': np.arange(0, n_train),
              'val': np.arange(n_train, n_train + n_val),
              'test': np.arange(n_train + n_val, n)}
    shapes = {}
    for name, idx in splits.items():
        shapes[name] = write_split(series, y_series, anchors, idx, out_dir, name, args)
        print(f'[写出] {name}: {shapes[name]} 个样本  '
              f'时间步 {int(anchors[idx[0]])}..{int(anchors[idx[-1]])}')

    meta = {
        'dataset': args.dataset, 'raw': raw_path, 'num_nodes': num_nodes,
        'total_steps': num_steps, 'seq_len': args.seq_len, 'pred_len': args.pred_len,
        'day_lag': args.day_lag, 'week_lag': args.week_lag,
        'steps_per_day': STEPS_PER_DAY, 'steps_per_week': STEPS_PER_WEEK,
        'missing_thr': args.missing_thr, 'time_feat': args.time_feat,
        'in_dim': 3 if args.time_feat == 'tod_dow' else 2,
        'fill': not args.no_fill,
        'y_scale': 'raw',   # y 为原始量纲，与基线评测口径一致
        'scaler': {'mean': mean, 'std': std},
        'clean_stats': clean_stats, 'drop_stats': drop_stats,
        'splits': shapes,
        'anchors': {'train': [int(anchors[0]), int(anchors[n_train - 1])],
                    'val': [int(anchors[n_train]), int(anchors[n_train + n_val - 1])],
                    'test': [int(anchors[n_train + n_val]), int(anchors[-1])]},
    }
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    check = verify(series, filled, out_dir, args)
    print('[校验] 全部通过：', check)


if __name__ == '__main__':
    main()
