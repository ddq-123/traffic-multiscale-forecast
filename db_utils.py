"""SQLite 存储层：切片规则、训练任务、训练指标、预测结果、多步评估指标。

训练脚本与可视化后端共用本模块，保证「训练过程指标、预测结果按统一格式存储」。
"""
import json
import os
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(BASE_DIR, 'webapp', 'traffic_pred.db')

SCHEMA = """
CREATE TABLE IF NOT EXISTS slice_rule (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    dataset TEXT NOT NULL,
    seq_len INTEGER NOT NULL,
    pred_len INTEGER NOT NULL,
    day_lag INTEGER NOT NULL,
    week_lag INTEGER NOT NULL,
    missing_thr REAL NOT NULL,
    time_feat TEXT NOT NULL,
    data_dir TEXT,
    note TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS train_run (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_id INTEGER,
    dataset TEXT,
    variant TEXT,
    params TEXT,
    save_path TEXT,
    log_path TEXT,
    status TEXT DEFAULT 'running',
    started_at TEXT,
    finished_at TEXT,
    best_epoch INTEGER,
    best_valid_loss REAL,
    test_mae REAL,
    test_mape REAL,
    test_rmse REAL
);

CREATE TABLE IF NOT EXISTS metric (
    run_id INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    train_loss REAL,
    train_mape REAL,
    train_rmse REAL,
    valid_loss REAL,
    valid_mape REAL,
    valid_rmse REAL,
    lr REAL,
    epoch_time REAL,
    PRIMARY KEY (run_id, epoch)
);

CREATE TABLE IF NOT EXISTS test_metric (
    run_id INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    mae REAL,
    mape REAL,
    rmse REAL,
    PRIMARY KEY (run_id, horizon)
);

CREATE TABLE IF NOT EXISTS prediction (
    run_id INTEGER NOT NULL,
    split TEXT,
    sample_idx INTEGER,
    anchor_t INTEGER,
    node_idx INTEGER,
    horizon INTEGER,
    y_true REAL,
    y_pred REAL
);

CREATE INDEX IF NOT EXISTS idx_pred_run ON prediction(run_id, split, node_idx);
CREATE INDEX IF NOT EXISTS idx_metric_run ON metric(run_id);
"""


def _now():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def connect(db_path=None):
    path = db_path or os.environ.get('PRED_DB', DEFAULT_DB)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path=None):
    conn = connect(db_path)
    conn.executescript(SCHEMA)
    # 兼容旧库：slice_rule 缺少 data_dir 列时补列
    cols = [r[1] for r in conn.execute("PRAGMA table_info(slice_rule)")]
    if 'data_dir' not in cols:
        conn.execute("ALTER TABLE slice_rule ADD COLUMN data_dir TEXT")
    conn.commit()
    return conn


# ---------------- 切片规则 ----------------
def upsert_rule(conn, name, dataset, seq_len, pred_len, day_lag, week_lag,
                missing_thr, time_feat, note='', data_dir=None):
    cur = conn.execute(
        "INSERT INTO slice_rule(name, dataset, seq_len, pred_len, day_lag, week_lag,"
        " missing_thr, time_feat, data_dir, note, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)"
        " ON CONFLICT(name) DO UPDATE SET dataset=excluded.dataset, seq_len=excluded.seq_len,"
        " pred_len=excluded.pred_len, day_lag=excluded.day_lag, week_lag=excluded.week_lag,"
        " missing_thr=excluded.missing_thr, time_feat=excluded.time_feat,"
        " data_dir=COALESCE(excluded.data_dir, slice_rule.data_dir), note=excluded.note",
        (name, dataset, seq_len, pred_len, day_lag, week_lag, missing_thr, time_feat,
         data_dir, note, _now()))
    conn.commit()
    if cur.lastrowid:
        return cur.lastrowid
    row = conn.execute("SELECT id FROM slice_rule WHERE name=?", (name,)).fetchone()
    return row['id']


def list_rules(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM slice_rule ORDER BY id DESC")]


def get_rule(conn, rule_id):
    row = conn.execute("SELECT * FROM slice_rule WHERE id=?", (rule_id,)).fetchone()
    return dict(row) if row else None


# ---------------- 训练任务 ----------------
def create_run(conn, rule_id, dataset, variant, params, save_path='', log_path=''):
    cur = conn.execute(
        "INSERT INTO train_run(rule_id, dataset, variant, params, save_path, log_path,"
        " status, started_at) VALUES(?,?,?,?,?,?,?,?)",
        (rule_id, dataset, variant, json.dumps(params, ensure_ascii=False),
         save_path, log_path, 'running', _now()))
    conn.commit()
    return cur.lastrowid


def finish_run(conn, run_id, status='finished', best_epoch=None, best_valid_loss=None,
               test_mae=None, test_mape=None, test_rmse=None):
    conn.execute(
        "UPDATE train_run SET status=?, finished_at=?, best_epoch=?, best_valid_loss=?,"
        " test_mae=?, test_mape=?, test_rmse=? WHERE id=?",
        (status, _now(), best_epoch, best_valid_loss, test_mae, test_mape, test_rmse, run_id))
    conn.commit()


def insert_metric(conn, run_id, epoch, train_loss, train_mape, train_rmse,
                  valid_loss, valid_mape, valid_rmse, lr, epoch_time):
    conn.execute(
        "INSERT OR REPLACE INTO metric(run_id, epoch, train_loss, train_mape, train_rmse,"
        " valid_loss, valid_mape, valid_rmse, lr, epoch_time) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (run_id, int(epoch), float(train_loss), float(train_mape), float(train_rmse),
         float(valid_loss), float(valid_mape), float(valid_rmse), float(lr), float(epoch_time)))
    conn.commit()


def insert_test_metrics(conn, run_id, rows):
    conn.executemany(
        "INSERT OR REPLACE INTO test_metric(run_id, horizon, mae, mape, rmse) VALUES(?,?,?,?,?)",
        [(run_id, int(h), float(m), float(p), float(r)) for h, m, p, r in rows])
    conn.commit()


def insert_predictions(conn, run_id, split, rows):
    conn.executemany(
        "INSERT INTO prediction(run_id, split, sample_idx, anchor_t, node_idx, horizon,"
        " y_true, y_pred) VALUES(?,?,?,?,?,?,?,?)",
        [(run_id, split, int(s), int(t), int(n), int(h), float(yt), float(yp))
         for s, t, n, h, yt, yp in rows])
    conn.commit()


# ---------------- 查询 ----------------
def list_runs(conn, limit=50, dataset=None):
    sql = "SELECT * FROM train_run"
    args = []
    if dataset:
        sql += " WHERE dataset=?"
        args.append(dataset)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(limit)
    return [dict(r) for r in conn.execute(sql, args)]


def get_run(conn, run_id):
    row = conn.execute("SELECT * FROM train_run WHERE id=?", (run_id,)).fetchone()
    return dict(row) if row else None


def get_metrics(conn, run_id):
    return [dict(r) for r in conn.execute(
        "SELECT * FROM metric WHERE run_id=? ORDER BY epoch", (run_id,))]


def get_test_metrics(conn, run_id):
    return [dict(r) for r in conn.execute(
        "SELECT * FROM test_metric WHERE run_id=? ORDER BY horizon", (run_id,))]


def get_prediction_nodes(conn, run_id, split='test'):
    rows = conn.execute(
        "SELECT DISTINCT node_idx FROM prediction WHERE run_id=? AND split=? ORDER BY node_idx",
        (run_id, split)).fetchall()
    return [r['node_idx'] for r in rows]


def get_prediction_series(conn, run_id, node_idx, split='test', limit=96):
    """取某节点连续若干样本的预测与真值，构成对比曲线。"""
    rows = conn.execute(
        "SELECT sample_idx, anchor_t, horizon, y_true, y_pred FROM prediction"
        " WHERE run_id=? AND split=? AND node_idx=? AND horizon=1"
        " ORDER BY sample_idx LIMIT ?", (run_id, split, node_idx, limit)).fetchall()
    return [dict(r) for r in rows]
