"""
跨尺度模型训练脚本。

示例：
    py -3.11 train_multiscale.py --data data/PEMS08_MS --dataset PEMS08 --epochs 30 \
        --batch_size 16 --device cuda:0 --save garage/ms_pems08 --record_db

消融变体通过 --no_day / --no_week / --no_cross / --fusion add 控制。
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import db_utils
import util
from dataset_multiscale import load_multiscale_dataset
from engine_multiscale import MSTrainer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, default='data/PEMS08_MS', help='跨尺度数据目录')
    p.add_argument('--dataset', type=str, default='PEMS08')
    p.add_argument('--adjdata', type=str, default=None, help='默认按数据集自动选择')
    p.add_argument('--adjtype', type=str, default='doubletransition')
    p.add_argument('--nhid', type=int, default=32, help='编码器通道数')
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--learning_rate', type=float, default=0.001)
    p.add_argument('--weight_decay', type=float, default=0.0001)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--save', type=str, default='garage/ms_model')
    p.add_argument('--seed', type=int, default=2025)
    p.add_argument('--max_train', type=int, default=0, help='>0 时只用前若干训练样本（冒烟/过拟合测试）')
    p.add_argument('--print_every', type=int, default=100)
    p.add_argument('--amp', action='store_true', help='混合精度训练')
    p.add_argument('--no_day', action='store_true', help='消融：去掉天尺度分支')
    p.add_argument('--no_week', action='store_true', help='消融：去掉周尺度分支')
    p.add_argument('--no_cross', action='store_true', help='消融：去掉跨尺度注意力交互')
    p.add_argument('--fusion', type=str, default='progressive', choices=['progressive', 'add'],
                   help='消融：渐进式融合 / 直接相加')
    p.add_argument('--record_db', action='store_true', help='把指标与预测写入 SQLite')
    p.add_argument('--db', type=str, default=None)
    p.add_argument('--rule_id', type=int, default=None)
    p.add_argument('--run_id', type=int, default=None)
    p.add_argument('--tag', type=str, default='', help='实验标签，写入 variant 字段')
    p.add_argument('--predict_samples', type=int, default=100)
    p.add_argument('--predict_nodes', type=int, default=30)
    return p.parse_args()


def variant_name(args):
    if args.tag:
        return args.tag
    parts = ['full']
    if args.no_day:
        parts.append('no_day')
    if args.no_week:
        parts.append('no_week')
    if args.no_cross:
        parts.append('no_cross')
    if args.fusion == 'add':
        parts.append('add_fusion')
    return '+'.join(parts)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    data = load_multiscale_dataset(args.data, args.batch_size)
    meta = data['meta']
    scaler = data['scaler']
    num_nodes = meta['num_nodes']
    seq_len = meta['seq_len']
    variant = variant_name(args)

    adjdata = args.adjdata or os.path.join('data', 'adj_mx_%s.pkl' % args.dataset.lower())
    _, _, adjacency = util.load_adj(adjdata, args.adjtype)
    supports = [torch.tensor(i, dtype=torch.float32).to(device) for i in adjacency]
    if supports[0].shape[0] != num_nodes:
        raise ValueError('邻接矩阵节点数 %d 与数据节点数 %d 不一致' % (supports[0].shape[0], num_nodes))

    engine = MSTrainer(scaler, meta['in_dim'], seq_len, num_nodes, args.nhid, args.dropout,
                       args.learning_rate, args.weight_decay, device, supports,
                       use_day=not args.no_day, use_week=not args.no_week,
                       use_cross=not args.no_cross, fusion=args.fusion, amp=args.amp)

    if args.max_train > 0:
        data['train_loader'].order = np.arange(min(args.max_train, len(data['train_ds'])))
        data['train_loader'].num_batch = int(len(data['train_loader'].order) // args.batch_size)
        data['val_loader'].num_batch = min(data['val_loader'].num_batch, 5)

    params = vars(args).copy()
    print('[配置] 数据集=%s 节点=%d T=%d 变体=%s 设备=%s' %
          (args.dataset, num_nodes, seq_len, variant, device), flush=True)
    print('[模型] 参数量 %.2f 万' % (sum(p.numel() for p in engine.model.parameters()) / 1e4), flush=True)

    conn = db_utils.init_db(args.db) if args.record_db else None
    run_id = args.run_id
    if conn is not None and run_id is None:
        rule_id = args.rule_id
        if rule_id is None:
            rule_id = db_utils.upsert_rule(
                conn, name='%s_T%d_D%d_W%d' % (args.dataset, meta['seq_len'], meta['day_lag'],
                                               meta['week_lag']),
                dataset=args.dataset, seq_len=meta['seq_len'], pred_len=meta['pred_len'],
                day_lag=meta['day_lag'], week_lag=meta['week_lag'],
                missing_thr=meta['missing_thr'], time_feat=meta['time_feat'],
                note='自动登记：由训练脚本根据 meta.json 生成')
        run_id = db_utils.create_run(conn, rule_id, args.dataset, variant, params,
                                     save_path=args.save)

    history = []
    best_valid = float('inf')
    best_epoch = 1
    best_path = args.save + '_best.pth'
    os.makedirs(os.path.dirname(best_path) or '.', exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        data['train_loader'].shuffle() if args.max_train == 0 else None
        train_loss, train_mape, train_rmse = [], [], []
        for it, (x_h, x_d, x_w, y) in enumerate(data['train_loader'].get_iterator()):
            loss, mape, rmse = engine.train(x_h, x_d, x_w, y)
            train_loss.append(loss)
            train_mape.append(mape)
            train_rmse.append(rmse)
            if it % args.print_every == 0:
                print('  Iter %03d | loss %.4f | mape %.4f | rmse %.4f'
                      % (it, loss, mape, rmse), flush=True)

        valid_loss, valid_mape, valid_rmse = [], [], []
        for x_h, x_d, x_w, y in data['val_loader'].get_iterator():
            loss, mape, rmse = engine.eval(x_h, x_d, x_w, y)
            valid_loss.append(loss)
            valid_mape.append(mape)
            valid_rmse.append(rmse)

        epoch_time = time.time() - t0
        mtrain = (float(np.mean(train_loss)), float(np.mean(train_mape)), float(np.mean(train_rmse)))
        mvalid = (float(np.mean(valid_loss)), float(np.mean(valid_mape)), float(np.mean(valid_rmse)))
        print('Epoch %03d | train loss %.4f mape %.4f rmse %.4f | valid loss %.4f mape %.4f rmse %.4f'
              ' | %.1fs' % (epoch, mtrain[0], mtrain[1], mtrain[2], mvalid[0], mvalid[1], mvalid[2],
                            epoch_time), flush=True)

        history.append({'epoch': epoch, 'train_loss': mtrain[0], 'train_mape': mtrain[1],
                        'train_rmse': mtrain[2], 'valid_loss': mvalid[0], 'valid_mape': mvalid[1],
                        'valid_rmse': mvalid[2], 'epoch_time': epoch_time})
        if conn is not None:
            db_utils.insert_metric(conn, run_id, epoch, mtrain[0], mtrain[1], mtrain[2],
                                   mvalid[0], mvalid[1], mvalid[2],
                                   args.learning_rate, epoch_time)

        if mvalid[0] < best_valid:
            best_valid = mvalid[0]
            best_epoch = epoch
            torch.save(engine.model.state_dict(), best_path)

    torch.save(engine.model.state_dict(), args.save + '_last.pth')
    history_path = args.save + '_history.json'
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    print('[保存] 最优模型 %s (epoch %d, valid loss %.4f)' % (best_path, best_epoch, best_valid))

    # ---------------- 测试集多步评估 ----------------
    engine.model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    preds, reals = [], []
    for x_h, x_d, x_w, y in data['test_loader'].get_iterator():
        preds.append(engine.predict(x_h, x_d, x_w).cpu().numpy())
        reals.append(y[:, 0])   # (B, N, H)，原始量纲
    yhat = np.concatenate(preds, axis=0)
    realy = np.concatenate(reals, axis=0)
    n_eval = realy.shape[0]
    yhat = yhat[:n_eval]

    test_rows = []
    for h in range(seq_len):
        mae, mape, rmse = util.metric(torch.from_numpy(yhat[:, :, h]),
                                      torch.from_numpy(realy[:, :, h]))
        test_rows.append((h + 1, mae, mape, rmse))
        print('步长 %2d | MAE %.4f | MAPE %.4f | RMSE %.4f' % (h + 1, mae, mape, rmse), flush=True)
    avg = (float(np.mean([r[1] for r in test_rows])), float(np.mean([r[2] for r in test_rows])),
           float(np.mean([r[3] for r in test_rows])))
    print('[汇总] 平均 MAE %.4f | MAPE %.4f | RMSE %.4f' % avg, flush=True)

    result = {'run_id': run_id, 'variant': variant, 'dataset': args.dataset,
              'num_nodes': num_nodes, 'best_epoch': best_epoch, 'best_valid_loss': best_valid,
              'test_avg': {'mae': avg[0], 'mape': avg[1], 'rmse': avg[2]},
              'test_per_horizon': [{'horizon': r[0], 'mae': r[1], 'mape': r[2], 'rmse': r[3]}
                                   for r in test_rows]}
    with open(args.save + '_result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print('[结果] ' + args.save + '_result.json')

    # ---------------- 预测样本落库（供可视化回溯） ----------------
    if conn is not None:
        db_utils.insert_test_metrics(conn, run_id, test_rows)
        ds = data['test_ds']
        n_pred = min(args.predict_samples, len(ds))
        n_nodes = min(args.predict_nodes, num_nodes)
        rows = []
        batch = []
        for i in range(n_pred):
            batch.append(ds[i])
            if len(batch) == args.batch_size or i == n_pred - 1:
                x_h = np.stack([b[0] for b in batch])
                x_d = np.stack([b[1] for b in batch])
                x_w = np.stack([b[2] for b in batch])
                y = np.stack([b[3] for b in batch])
                pred = engine.predict(x_h, x_d, x_w).cpu().numpy()      # (b, N, H)
                truth = y[:, 0]                                          # (b, N, H) 原始量纲
                base = i - len(batch) + 1
                for j in range(len(batch)):
                    anchor = int(ds.anchor_time(base + j))
                    for node in range(n_nodes):
                        for h in range(seq_len):
                            rows.append((base + j, anchor, node, h + 1,
                                         float(truth[j, node, h]), float(pred[j, node, h])))
                batch = []
        db_utils.insert_predictions(conn, run_id, 'test', rows)
        db_utils.finish_run(conn, run_id, 'finished', best_epoch, best_valid, avg[0], avg[1], avg[2])
        print('[数据库] run_id=%d，写入 %d 轮指标、%d 条预测记录' % (run_id, len(history), len(rows)))


if __name__ == '__main__':
    main()
