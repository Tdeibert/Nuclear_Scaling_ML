"""Immutable detection snapshots and transactional, append-only review history."""
import csv
import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

STATES = ('unreviewed', 'valid', 'invalid', 'uncertain')
REASONS = ('segmentation artifact', 'merged nuclei', 'edge object', 'no nucleus',
           'poor focus', 'bad droplet', 'other')
REQUIRED = ('nucleus_id', 'condition', 'FOV', 'time_min', 'frame_index', 'best_z',
            'centroid_x', 'centroid_y', 'area_um2')


def load_project(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    for key in ('dataset_id', 'detections', 'database', 'sources'):
        if not cfg.get(key):
            raise ValueError(f'Missing configuration: {key}')
    cfg['_base'] = str(path.parent)
    cfg['_config'] = str(path)
    if not isinstance(cfg.get('crop_size', 64), int) or cfg.get('crop_size', 64) < 1:
        raise ValueError('crop_size must be a positive integer')
    for source in cfg['sources'].values():
        if source.get('axes') not in ('YX', 'ZYX', 'TYX', 'TZYX'):
            raise ValueError('Source axes must be YX, ZYX, TYX or TZYX')
    with resolve(cfg, cfg['detections']).open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('No detections')
    seen = set()
    for row in rows:
        for key in REQUIRED:
            if row.get(key, '') == '':
                raise ValueError(f'Missing detection field: {key}')
        if row['FOV'] not in cfg['sources']:
            raise ValueError(f"Unknown FOV: {row['FOV']}")
        for key in ('time_min', 'centroid_x', 'centroid_y', 'area_um2'):
            row[key] = float(row[key])
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f'{key} must be finite and nonnegative')
        for key in ('frame_index', 'best_z', 'label_id'):
            if row.get(key, '') != '':
                value = float(row[key])
                if not math.isfinite(value) or value < 0 or not value.is_integer():
                    raise ValueError(f'{key} must be a nonnegative integer')
                row[key] = int(value)
        if row.get('label_id') == 0:
            raise ValueError('label_id must be positive (zero is background)')
        identity = [cfg['dataset_id'], row['FOV'], row['frame_index'], row['nucleus_id']]
        row['detection_id'] = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        if row['detection_id'] in seen:
            raise ValueError(f'Duplicate detection: {identity}')
        seen.add(row['detection_id'])
    return cfg, rows


def resolve(cfg, path):
    return (Path(cfg['_base']) / path).resolve()


class Store:
    def __init__(self, path, cfg, rows):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS detections (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS decisions (
          event_id INTEGER PRIMARY KEY AUTOINCREMENT,
          detection_id TEXT NOT NULL REFERENCES detections(id),
          timestamp_utc TEXT NOT NULL, reviewer TEXT NOT NULL,
          old_state TEXT NOT NULL, state TEXT NOT NULL,
          reason TEXT NOT NULL, note TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS decision_lookup ON decisions(detection_id,event_id);
        CREATE TRIGGER IF NOT EXISTS immutable_detection_update BEFORE UPDATE ON detections
          BEGIN SELECT RAISE(ABORT,'Raw detections are immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_detection_delete BEFORE DELETE ON detections
          BEGIN SELECT RAISE(ABORT,'Raw detections are immutable'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_event_update BEFORE UPDATE ON decisions
          BEGIN SELECT RAISE(ABORT,'Audit history is append-only'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_event_delete BEFORE DELETE ON decisions
          BEGIN SELECT RAISE(ABORT,'Audit history is append-only'); END;
        ''')
        provenance = json.dumps({k: cfg.get(k) for k in ('dataset_id', 'sources', 'model')}, sort_keys=True)
        with self.db:
            previous = self.db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()
            if previous and previous[0] != provenance:
                raise ValueError('Source/model provenance changed; use a new database')
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('provenance',?)", (provenance,))
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('schema_version','1')")
            for row in rows:
                payload = json.dumps(row, sort_keys=True)
                old = self.db.execute('SELECT payload FROM detections WHERE id=?', (row['detection_id'],)).fetchone()
                if old and old[0] != payload:
                    raise ValueError('Detection changed; use a new dataset/database version')
                self.db.execute('INSERT OR IGNORE INTO detections VALUES (?,?)', (row['detection_id'], payload))

    def current(self, key):
        row = self.db.execute('SELECT * FROM decisions WHERE detection_id=? ORDER BY event_id DESC LIMIT 1', (key,)).fetchone()
        return dict(row) if row else dict(state='unreviewed', reason='', note='', reviewer='', event_id=None)

    def decide(self, key, state, reason='', note='', reviewer=''):
        if state not in STATES or (reason and reason not in REASONS):
            raise ValueError('Invalid state or reason')
        if state in ('invalid', 'uncertain') and not reason:
            raise ValueError('Choose a reason for invalid or uncertain examples')
        if not reviewer.strip():
            raise ValueError('Enter a reviewer name')
        if state == 'unreviewed':
            reason, note = '', ''
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            old = self.current(key)
            self.db.execute('INSERT INTO decisions (detection_id,timestamp_utc,reviewer,old_state,state,reason,note) VALUES (?,?,?,?,?,?,?)',
                            (key, datetime.now(timezone.utc).isoformat(), reviewer.strip(), old['state'], state, reason, note))

    def history(self, key):
        return [dict(r) for r in self.db.execute('SELECT * FROM decisions WHERE detection_id=? ORDER BY event_id', (key,))]

    def close(self):
        self.db.close()
