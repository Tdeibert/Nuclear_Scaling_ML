"""Notebook entry point; snapshots isolate reviewed data from later cell mutations."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from .core import load_project, resolve, Store
from .images import Images


def _digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.digest()


class CurationSession:
    """Owns review storage; closing the viewer alone does not close the session."""
    def __init__(self, project, show=True):
        self.project = Path(project).resolve()
        self.cfg, self.rows = load_project(self.project)
        self.images = Images(self.cfg)
        for row in self.rows:
            self.images.validate(row)
        self.store = Store(resolve(self.cfg, self.cfg['database']), self.cfg, self.rows)
        self.viewer = self.widget = None
        self.closed = False
        if show:
            try:
                self.show()
            except Exception:
                self.close()
                raise

    def show(self):
        """Nonblocking: enable `%gui qt` in the notebook before calling."""
        self._check()
        if self.viewer is not None:
            return self.viewer
        import napari
        from .gui import Curator
        self.viewer = napari.Viewer(title='Nuclear Segmentation Curator — notebook')
        self.widget = Curator(self.viewer, self.cfg, self.rows, self.store, self.images)
        self.viewer.window.add_dock_widget(self.widget, area='right', name='Curation')
        return self.viewer

    def _check(self):
        if self.closed:
            raise RuntimeError('Session is closed; use resume_curation(project)')

    def to_dataframe(self):
        """Fresh copy with the latest saved decisions; input dataframe is untouched."""
        self._check()
        import pandas as pd
        result = []
        for row in self.rows:
            decision = self.store.current(row['detection_id'])
            result.append(dict(row, **{f'curation_{k}': decision.get(k) for k in
                ('reason', 'note', 'reviewer', 'event_id', 'timestamp_utc')},
                curation_state=decision['effective_state'], curation_review_state=decision['state'],
                curation_reviewed=decision['reviewed'], curation_included=decision['included'],
                **{f'centrosome_{k}': v for k, v in self.store.centrosome(row['detection_id']).items() if k not in ('detection_id','action')}))
        return pd.DataFrame(result)

    def export(self, destination):
        self._check()
        from .export import export_examples
        return export_examples(self.cfg, self.rows, self.store, self.images, destination)

    def close(self):
        if not self.closed:
            if self.viewer is not None:
                self.viewer.close()
            self.store.close()
            self.closed = True


def resume_curation(project, *, show=True):
    """Resume a saved snapshot without reloading the original notebook arrays."""
    return CurationSession(project, show=show)


def open_in_separate_process(project, *, log_path=None, python=None, env=None):
    """Open the standard curator GUI for a saved session in its own Python process.

    Equivalent to `nuclear-curator open project.json`. A native Qt/OpenGL crash then
    cannot kill the notebook kernel, and no `%gui qt` is needed. Decisions are saved
    to the session database as usual; read them afterwards with
    `resume_curation(project, show=False)`. env: extra environment variables for the
    viewer process only (for example QT_XCB_GL_INTEGRATION='xcb_egl').
    """
    import os
    import subprocess
    import sys
    project = Path(project).resolve()
    if not project.is_file():
        raise FileNotFoundError(project)
    child_env = dict(os.environ, **(env or {}))
    child_env.setdefault('QT_API', 'pyqt6')
    log_path = Path(log_path) if log_path else project.parent / 'viewer.log'
    with log_path.open('w') as log:
        return subprocess.Popen([python or sys.executable, '-m', 'nuclear_curator.cli', 'open', str(project)],
                                env=child_env, stdout=log, stderr=subprocess.STDOUT)


def curate(detections, images, *, axes, dataset_id, session_dir, masks=None,
           model=None, source_references=None, reviewer='', crop_size=64, show=True,
           channels=None, colormaps=None, plot=None):
    """Create/reuse a persistent snapshot, then open a nonblocking napari viewer.

    images/masks: dictionaries mapping string FOV IDs to NumPy arrays.
    axes: one axis string or dictionary per FOV. source_references: JSON metadata
    per FOV (original paths, channels, preprocessing, etc.). Arrays are saved as
    NPY snapshots so further notebook changes cannot alter reviewed examples.
    Existing sessions must match exactly; use resume_curation to skip comparison.

    Multichannel images use an axes string containing C (e.g. 'ZCYX'); masks then
    use the same axes without C. channels/colormaps: one list for all FOVs, or a
    dictionary per FOV, naming and coloring each channel layer. plot: optional
    dictionary choosing the review scatter plot columns, e.g.
    dict(x='volume_um3', y='area_um2', x_label='Volume', x_units='µm³', ...).
    Defaults remain time_min versus area_um2.
    """
    import numpy as np
    import pandas as pd
    if not isinstance(detections, pd.DataFrame):
        raise TypeError('detections must be a pandas DataFrame')
    if not images or any(not isinstance(k, str) for k in images):
        raise ValueError('images must map string FOV IDs to arrays')
    masks = {} if masks is None else masks
    source_references = {} if source_references is None else source_references
    if set(masks) - set(images) or set(source_references) - set(images):
        raise ValueError('Mask/reference FOVs must exist in images')
    reserved = [c for c in detections if c == 'detection_id' or str(c).startswith(('curation_', 'centrosome_'))]
    if reserved:
        raise ValueError(f'Pass original detections, without review columns: {reserved}')
    destination = Path(session_dir).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.curator-', dir=destination.parent))
    try:
        sources = {}
        for i, (fov, array) in enumerate(images.items()):
            source = dict(axes=axes if isinstance(axes, str) else axes[fov])
            for kind, value in [('image', array), ('mask', masks.get(fov))]:
                if value is None:
                    if kind == 'image':
                        raise ValueError('Image arrays cannot be None')
                    continue
                if not isinstance(value, np.ndarray) or value.dtype.kind not in 'buif':
                    raise TypeError('Images and masks must be real numeric NumPy arrays')
                filename = f'{i:04d}-{kind}.npy'
                np.save(staging / filename, value, allow_pickle=False)
                source[kind] = filename
            source['upstream_reference'] = source_references.get(fov)
            for key, value in (('channels', channels), ('colormaps', colormaps)):
                value = value.get(fov) if isinstance(value, dict) else value
                if value is not None:
                    if 'C' not in source['axes']:
                        raise ValueError(f'{key} requires a C axis in axes')
                    source[key] = [str(v) for v in value]
            sources[fov] = source
        detections.to_csv(staging / 'detections.csv', index=False)
        cfg = dict(dataset_id=dataset_id, detections='detections.csv', database='curation.sqlite',
                   sources=sources, model=model or {}, reviewer=reviewer, crop_size=crop_size)
        if plot:
            cfg['plot'] = dict(plot)
        (staging / 'project.json').write_text(json.dumps(cfg, indent=2, sort_keys=True))
        validated, rows = load_project(staging / 'project.json')
        loader = Images(validated)
        for row in rows:
            loader.validate(row)
        loader.stack.cache_clear()
        if destination.exists():
            for path in staging.iterdir():
                existing = destination / path.name
                if not existing.is_file() or _digest(path) != _digest(existing):
                    raise ValueError('Session inputs changed. Choose a new session_dir, or use '
                                     'resume_curation(existing_project) to review its saved inputs.')
        else:
            staging.rename(destination)
        return CurationSession(destination / 'project.json', show=show)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
