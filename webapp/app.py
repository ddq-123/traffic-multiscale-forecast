"""
交通流量预测可视化仿真系统后端（Flask + SQLite）。

功能菜单：
    切片规则 / 训练控制 / 训练监控 / 预测展示 / 历史回溯
接口前缀统一为 /api。
"""
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime

from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
import db_utils  # noqa: E402

APP_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(APP_DIR, 'logs')
os.makedirs(LOG_DIR, exist_ok=True)

app = Flask(__name__, template_folder='templates', static_folder='static')
PROCS = {}
PREP_JOBS = {}

VARIANTS = {
    'full': [],
    'no_week': ['--no_week'],
    'no_day': ['--no_day'],
    'no_cross': ['--no_cross'],
    'add_fusion': ['--fusion', 'add'],
}


def _db():
    return db_utils.init_db()


def _scan_datasets():
    """扫描 data/*_MS 目录，登记内生切片规则。"""
    conn = _db()
    root = os.path.join(BASE_DIR, 'data')
    found = []
    for name in sorted(os.listdir(root)):
        meta_path = os.path.join(root, name, 'meta.json')
        if not os.path.isdir(os.path.join(root, name)) or not os.path.exists(meta_path):
            continue
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        rel = os.path.join('data', name)
        rules = db_utils.list_rules(conn)
        rule_name = '%s_T%d_D%d_W%d' % (meta['dataset'], meta['seq_len'], meta['day_lag'],
                                        meta['week_lag'])
        exists = [r for r in rules if r['name'] == rule_name]
        rule_id = db_utils.upsert_rule(
            conn, name=rule_name, dataset=meta['dataset'], seq_len=meta['seq_len'],
            pred_len=meta['pred_len'], day_lag=meta['day_lag'], week_lag=meta['week_lag'],
            missing_thr=meta['missing_thr'], time_feat=meta['time_feat'],
            note='内置：由 %s/meta.json 自动登记' % rel, data_dir=rel)
        found.append({**db_utils.get_rule(conn, rule_id),
                      'samples': meta['splits'],
                      'dropped': meta['drop_stats']['dropped_by_missing']})
    conn.close()
    return found


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/overview')
def overview():
    datasets = _scan_datasets()
    conn = _db()
    runs = db_utils.list_runs(conn, limit=20)
    conn.close()
    return jsonify({'datasets': datasets, 'runs': runs})


# ---------------- 切片规则 ----------------
@app.route('/api/rules', methods=['GET'])
def get_rules():
    conn = _db()
    rules = db_utils.list_rules(conn)
    conn.close()
    return jsonify(rules)


@app.route('/api/rules', methods=['POST'])
def add_rule():
    body = request.get_json(force=True)
    name = (body.get('name') or '').strip()
    if not name:
        return jsonify({'error': '规则名称不能为空'}), 400
    conn = _db()
    rule_id = db_utils.upsert_rule(
        conn, name=name, dataset=body.get('dataset', 'PEMS08'),
        seq_len=int(body.get('seq_len', 12)), pred_len=int(body.get('pred_len', 12)),
        day_lag=int(body.get('day_lag', 3)), week_lag=int(body.get('week_lag', 1)),
        missing_thr=float(body.get('missing_thr', 0.05)),
        time_feat=body.get('time_feat', 'tod'),
        note=body.get('note', '前端新增'), data_dir=None)
    rule = db_utils.get_rule(conn, rule_id)
    conn.close()
    return jsonify(rule)


@app.route('/api/rules/<int:rule_id>/prepare', methods=['POST'])
def prepare_rule(rule_id):
    """按规则重新执行切片，把数据写到 data/<dataset>_MS_r<rule_id>。"""
    conn = _db()
    rule = db_utils.get_rule(conn, rule_id)
    conn.close()
    if rule is None:
        return jsonify({'error': '规则不存在'}), 404
    if PREP_JOBS.get(rule_id, {}).get('status') == 'running':
        return jsonify({'error': '该规则正在生成中'}), 409

    out_rel = os.path.join('data', '%s_MS_r%d' % (rule['dataset'], rule_id))
    cmd = [sys.executable, 'prepare_multiscale.py',
           '--dataset', rule['dataset'], '--seq_len', str(rule['seq_len']),
           '--pred_len', str(rule['pred_len']), '--day_lag', str(rule['day_lag']),
           '--week_lag', str(rule['week_lag']), '--missing_thr', str(rule['missing_thr']),
           '--time_feat', rule['time_feat'], '--out', out_rel]
    log_path = os.path.join(LOG_DIR, 'prepare_rule_%d.log' % rule_id)
    log_file = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(cmd, cwd=BASE_DIR, stdout=log_file, stderr=subprocess.STDOUT)
    PREP_JOBS[rule_id] = {'status': 'running', 'pid': proc.pid, 'log': log_path}

    def _wait():
        code = proc.wait()
        log_file.close()
        PREP_JOBS[rule_id]['status'] = 'finished' if code == 0 else 'failed'
        if code == 0:
            conn2 = _db()
            conn2.execute("UPDATE slice_rule SET data_dir=? WHERE id=?", (out_rel, rule_id))
            conn2.commit()
            conn2.close()

    threading.Thread(target=_wait, daemon=True).start()
    return jsonify({'status': 'running', 'log': log_path})


@app.route('/api/rules/<int:rule_id>/prepare/status')
def prepare_status(rule_id):
    job = PREP_JOBS.get(rule_id)
    if not job:
        return jsonify({'status': 'idle'})
    tail = ''
    if os.path.exists(job['log']):
        with open(job['log'], 'r', encoding='utf-8', errors='ignore') as f:
            tail = ''.join(f.readlines()[-12:])
    return jsonify({'status': job['status'], 'tail': tail})


# ---------------- 训练 ----------------
@app.route('/api/train/start', methods=['POST'])
def train_start():
    body = request.get_json(force=True)
    conn = _db()
    rule = db_utils.get_rule(conn, int(body['rule_id']))
    if rule is None or not rule.get('data_dir'):
        conn.close()
        return jsonify({'error': '该规则还没有对应的切片数据，请先生成'}), 400
    data_dir = os.path.join(BASE_DIR, rule['data_dir'])
    if not os.path.exists(os.path.join(data_dir, 'meta.json')):
        conn.close()
        return jsonify({'error': '切片数据目录不存在：%s' % rule['data_dir']}), 400

    variant = body.get('variant', 'full')
    if variant not in VARIANTS:
        conn.close()
        return jsonify({'error': '未知变体'}), 400

    params = {
        'epochs': int(body.get('epochs', 30)),
        'batch_size': int(body.get('batch_size', 16)),
        'learning_rate': float(body.get('learning_rate', 0.002)),
        'nhid': int(body.get('nhid', 32)),
        'dropout': float(body.get('dropout', 0.3)),
        'amp': bool(body.get('amp', True)),
        'device': body.get('device', 'cuda:0'),
        'variant': variant,
    }
    save = 'garage/ms_run_%s' % datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(LOG_DIR, 'train_%s.log' % datetime.now().strftime('%Y%m%d_%H%M%S'))
    run_id = db_utils.create_run(conn, rule['id'], rule['dataset'], variant, params,
                                 save_path=save, log_path=log_path)
    conn.close()

    cmd = [sys.executable, 'train_multiscale.py', '--data', rule['data_dir'],
           '--dataset', rule['dataset'], '--epochs', str(params['epochs']),
           '--batch_size', str(params['batch_size']),
           '--learning_rate', str(params['learning_rate']), '--nhid', str(params['nhid']),
           '--dropout', str(params['dropout']), '--device', params['device'],
           '--save', save, '--record_db', '--run_id', str(run_id),
           '--rule_id', str(rule['id']), '--tag', variant, '--print_every', '200']
    cmd += VARIANTS[variant]
    if params['amp']:
        cmd.append('--amp')

    log_file = open(log_path, 'w', encoding='utf-8')
    env = os.environ.copy()
    env['PRED_DB'] = os.environ.get('PRED_DB', db_utils.DEFAULT_DB)
    env['PYTHONIOENCODING'] = 'utf-8'
    proc = subprocess.Popen(cmd, cwd=BASE_DIR, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    PROCS[run_id] = proc

    def _wait():
        code = proc.wait()
        log_file.close()
        c = _db()
        run = db_utils.get_run(c, run_id)
        if run and run['status'] == 'running':
            db_utils.finish_run(c, run_id, 'finished' if code == 0 else 'failed')
        c.close()

    threading.Thread(target=_wait, daemon=True).start()
    return jsonify({'run_id': run_id, 'save_path': save, 'log_path': log_path})


@app.route('/api/train/stop/<int:run_id>', methods=['POST'])
def train_stop(run_id):
    proc = PROCS.get(run_id)
    if proc and proc.poll() is None:
        proc.terminate()
        return jsonify({'status': 'terminated'})
    return jsonify({'status': 'not_running'})


@app.route('/api/runs')
def runs():
    conn = _db()
    rows = db_utils.list_runs(conn, limit=int(request.args.get('limit', 50)),
                              dataset=request.args.get('dataset'))
    conn.close()
    return jsonify(rows)


@app.route('/api/runs/<int:run_id>')
def run_detail(run_id):
    conn = _db()
    run = db_utils.get_run(conn, run_id)
    if run is None:
        conn.close()
        return jsonify({'error': '不存在'}), 404
    metrics = db_utils.get_metrics(conn, run_id)
    test_metrics = db_utils.get_test_metrics(conn, run_id)
    nodes = db_utils.get_prediction_nodes(conn, run_id)
    conn.close()
    tail = ''
    if run['log_path'] and os.path.exists(run['log_path']):
        with open(run['log_path'], 'r', encoding='utf-8', errors='ignore') as f:
            tail = ''.join(f.readlines()[-15:])
    return jsonify({'run': run, 'metrics': metrics, 'test_metrics': test_metrics,
                    'nodes': nodes, 'log_tail': tail})


@app.route('/api/runs/<int:run_id>/prediction')
def run_prediction(run_id):
    node = int(request.args.get('node', 0))
    split = request.args.get('split', 'test')
    limit = int(request.args.get('limit', 96))
    conn = _db()
    rows = db_utils.get_prediction_series(conn, run_id, node, split, limit)
    conn.close()
    return jsonify({'node': node, 'rows': rows})


def main():
    _scan_datasets()
    port = int(os.environ.get('PORT', 5000))
    print('可视化系统启动：http://127.0.0.1:%d' % port)
    app.run(host='127.0.0.1', port=port, debug=False, threaded=True)


if __name__ == '__main__':
    main()
