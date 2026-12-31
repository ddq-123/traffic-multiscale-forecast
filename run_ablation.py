"""
消融实验脚本：依次训练 full / no_week / no_day / no_cross / add_fusion 五个变体，
汇总测试集指标到 garage/ablation_<dataset>.json，便于直接生成报告表格。

用法：
    py -3.11 run_ablation.py --dataset PEMS08 --epochs 20
"""
import argparse
import json
import os
import subprocess
import sys

VARIANTS = [
    ('full', []),
    ('no_week', ['--no_week']),
    ('no_day', ['--no_day']),
    ('no_cross', ['--no_cross']),
    ('add_fusion', ['--fusion', 'add']),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='PEMS08', choices=['PEMS04', 'PEMS08'])
    p.add_argument('--data', type=str, default=None)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--learning_rate', type=float, default=0.002)
    p.add_argument('--device', type=str, default='cuda:0')
    p.add_argument('--variants', type=str, default='all',
                   help='逗号分隔的变体名，all 表示全部')
    p.add_argument('--record_db', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    data = args.data or os.path.join('data', '%s_MS' % args.dataset)
    want = [v for v, _ in VARIANTS] if args.variants == 'all' else args.variants.split(',')

    results = []
    for name, flags in VARIANTS:
        if name not in want:
            continue
        save = os.path.join('garage', 'abl_%s_%s' % (args.dataset, name))
        cmd = [sys.executable, 'train_multiscale.py', '--data', data,
               '--dataset', args.dataset, '--epochs', str(args.epochs),
               '--batch_size', str(args.batch_size),
               '--learning_rate', str(args.learning_rate),
               '--device', args.device, '--save', save, '--tag', name,
               '--print_every', '300'] + flags
        if args.record_db:
            cmd.append('--record_db')
        print('\n' + '=' * 64)
        print('训练变体：%s' % name)
        print('=' * 64, flush=True)
        subprocess.run(cmd, cwd=base, check=True)
        with open(save + '_result.json', 'r', encoding='utf-8') as f:
            results.append(json.load(f))

    out = os.path.join('garage', 'ablation_%s.json' % args.dataset)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print('\n%-12s %8s %8s %8s %10s' % ('变体', 'MAE', 'MAPE', 'RMSE', 'valid_loss'))
    print('-' * 52)
    for r in results:
        print('%-12s %8.4f %8.4f %8.4f %10.4f' % (
            r['variant'], r['test_avg']['mae'], r['test_avg']['mape'],
            r['test_avg']['rmse'], r['best_valid_loss']))
    print('\n[汇总] ' + out)


if __name__ == '__main__':
    main()
