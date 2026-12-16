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
BASE_AXES = ('YX', 'ZYX', 'TYX', 'TZYX')
DEFAULT_PLOT = dict(x='time_min', y='area_um2', x_label='Time', x_units='min',
                    y_label='Cross-sectional area', y_units='µm²')


def mask_axes(axes):
    """Masks share the image axes without the channel axis."""
    return axes.replace('C', '')


def valid_axes(axes):
    """YX/ZYX/TYX/TZYX, optionally with one C axis anywhere before Y."""
    if not isinstance(axes, str):
        return False
    if 'C' not in axes:
        return axes in BASE_AXES
    return axes.count('C') == 1 and mask_axes(axes) in BASE_AXES and axes.index('C') < axes.index('Y')


def plot_settings(cfg):
    return dict(DEFAULT_PLOT, **(cfg.get('plot') or {}))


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
        if not valid_axes(source.get('axes')):
            raise ValueError('Source axes must be YX, ZYX, TYX or TZYX, optionally with one C '
                             'channel axis before YX (e.g. ZCYX)')
    plot = plot_settings(cfg)
    extra_numeric = [plot[k] for k in ('x', 'y') if plot[k] not in ('time_min', 'area_um2')]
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
        for key in extra_numeric:
            if key not in row or row[key] == '':
                raise ValueError(f'Missing plot column: {key}')
            row[key] = float(row[key])
            if not math.isfinite(row[key]):
                raise ValueError(f'Plot column {key} must be finite')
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
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS centrosome_events (
          event_id INTEGER PRIMARY KEY AUTOINCREMENT,
          detection_id TEXT NOT NULL REFERENCES detections(id),
          timestamp_utc TEXT NOT NULL, reviewer TEXT NOT NULL,
          action TEXT NOT NULL CHECK(action IN ('set','clear')),
          frame_index INTEGER, z_index INTEGER, y_px REAL, x_px REAL);
        CREATE INDEX IF NOT EXISTS centrosome_lookup ON centrosome_events(detection_id,event_id);
        CREATE TRIGGER IF NOT EXISTS immutable_centrosome_update BEFORE UPDATE ON centrosome_events
          BEGIN SELECT RAISE(ABORT,'Centrosome history is append-only'); END;
        CREATE TRIGGER IF NOT EXISTS immutable_centrosome_delete BEFORE DELETE ON centrosome_events
          BEGIN SELECT RAISE(ABORT,'Centrosome history is append-only'); END;
        """)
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
        decision = dict(row) if row else dict(state='unreviewed', reason='', note='', reviewer='', event_id=None)
        decision['effective_state'] = 'valid' if decision['state'] == 'unreviewed' else decision['state']
        decision['reviewed'] = decision['state'] != 'unreviewed'
        decision['included'] = decision['effective_state'] == 'valid'
        return decision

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

    def centrosome(self, key):
        event = self.db.execute('SELECT * FROM centrosome_events WHERE detection_id=? ORDER BY event_id DESC LIMIT 1', (key,)).fetchone()
        if not event:
            return dict(status='unannotated', x_px=None, y_px=None, z_index=None,
                        frame_index=None, event_id=None, reviewer=None, timestamp_utc=None)
        return dict(dict(event), status='placed' if event['action'] == 'set' else 'cleared')

    def centrosome_history(self, key):
        return [dict(r) for r in self.db.execute('SELECT * FROM centrosome_events WHERE detection_id=? ORDER BY event_id', (key,))]

    def set_centrosome(self, key, position, shape=None, reviewer=''):
        """position is TZYX in zero-based source pixels; None appends a clear event."""
        if not reviewer.strip():
            raise ValueError('Enter a reviewer name before placing a centrosome')
        row = self.db.execute('SELECT payload FROM detections WHERE id=?', (key,)).fetchone()
        if row is None:
            raise ValueError('Unknown detection')
        if position is None:
            action, values = 'clear', (None, None, None, None)
        else:
            if len(position) != 4 or shape is None or len(shape) != 4:
                raise ValueError('Expected TZYX position and image shape')
            t, z, y, x = map(float, position)
            if not all(math.isfinite(v) and 0 <= v < n for v, n in zip((t,z,y,x), shape)):
                raise ValueError('Centrosome is outside image bounds')
            if not t.is_integer() or not z.is_integer() or int(t) != json.loads(row[0])['frame_index']:
                raise ValueError('Place the centrosome at the selected nucleus time point and an integer z plane')
            action, values = 'set', (int(t), int(z), y, x)
        with self.db:
            self.db.execute('INSERT INTO centrosome_events (detection_id,timestamp_utc,reviewer,action,frame_index,z_index,y_px,x_px) VALUES (?,?,?,?,?,?,?,?)',
                (key, datetime.now(timezone.utc).isoformat(), reviewer.strip(), action, *values))

    def close(self):
        self.db.close()
