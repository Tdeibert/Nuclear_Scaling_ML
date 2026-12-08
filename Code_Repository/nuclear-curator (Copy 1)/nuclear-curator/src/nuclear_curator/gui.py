import getpass
from datetime import datetime
import numpy as np
import napari
import pyqtgraph as pg
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QLineEdit, QMessageBox, QFileDialog)
from .core import REASONS, resolve
from .export import export_examples

COLORS = dict(unreviewed='#a0a7b4', valid='#36bd83', invalid='#ee6171', uncertain='#edbe51')


class Curator(QWidget):
    def __init__(self, viewer, cfg, rows, store, images):
        super().__init__()
        self.viewer, self.cfg, self.rows, self.store, self.images = viewer, cfg, rows, store, images
        self.index, self.fov = 0, None
        self.image_layer = self.mask_layer = self.points = self.marker = None
        layout = QVBoxLayout(self)
        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', 'Time', units='min')
        self.plot.setLabel('left', 'Cross-sectional area', units='µm²')
        self.plot.setMinimumSize(420, 280)
        self.scatter = pg.ScatterPlotItem()
        self.plot.addItem(self.scatter)
        self.scatter.sigClicked.connect(lambda item, points, event: self.select(int(points[0].data())) if len(points) > 0 else None)
        layout.addWidget(self.plot)
        layout.addWidget(QLabel('Gray: unreviewed   Green: valid   Red: invalid   Gold: uncertain'))
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.reviewer = QLineEdit(cfg.get('reviewer', getpass.getuser()))
        self.reviewer.setPlaceholderText('Reviewer (required)')
        layout.addWidget(self.reviewer)
        self.reason = QComboBox()
        self.reason.addItems(['Choose reason…'] + list(REASONS))
        layout.addWidget(self.reason)
        self.note = QLineEdit()
        self.note.setPlaceholderText('Optional note')
        layout.addWidget(self.note)
        for buttons in [ [('Valid [A]', 'valid'), ('Invalid [X]', 'invalid')],
                         [('Uncertain [U]', 'uncertain'), ('Restore [R]', 'unreviewed')] ]:
            bar = QHBoxLayout()
            for title, state in buttons:
                b = QPushButton(title)
                b.clicked.connect(lambda checked=False, s=state: self.decide(s))
                bar.addWidget(b)
            layout.addLayout(bar)
        bar = QHBoxLayout()
        for title, delta in [('Previous [P]', -1), ('Next [N]', 1)]:
            b = QPushButton(title)
            b.clicked.connect(lambda checked=False, d=delta: self.select((self.index+d) % len(rows)))
            bar.addWidget(b)
        layout.addLayout(bar)
        history = QPushButton('Show review history')
        history.clicked.connect(self.show_history)
        layout.addWidget(history)
        export = QPushButton('Export training snapshot…')
        export.clicked.connect(self.export)
        layout.addWidget(export)
        layout.addWidget(QLabel('Click a plot point or image centroid. Keys work when the viewer has focus.\nDecisions save immediately; restore adds an audit event.'))
        for key, state in [('a','valid'), ('x','invalid'), ('u','uncertain'), ('r','unreviewed')]:
            viewer.bind_key(key, lambda v, s=state: self.decide(s), overwrite=True)
        viewer.bind_key('n', lambda v: self.select((self.index+1) % len(rows)), overwrite=True)
        viewer.bind_key('p', lambda v: self.select((self.index-1) % len(rows)), overwrite=True)
        self.select(0)

    def draw_plot(self):
        spots = []
        for i, row in enumerate(self.rows):
            state = self.store.current(row['detection_id'])['state']
            spots.append(dict(pos=(row['time_min'], row['area_um2']), data=i,
                brush=COLORS[state], size=14 if i == self.index else 8,
                pen=pg.mkPen('white', width=2) if i == self.index else None))
        self.scatter.setData(spots)
        if self.points is not None:
            self.points.face_color = [COLORS[self.store.current(self.rows[i]['detection_id'])['state']] for i in self.local_indices]

    def select(self, index):
        row = self.rows[index]
        try:
            self.images.validate(row)
            if row['FOV'] != self.fov:
                image = self.images.stack(row['FOV'])
                mask = self.images.stack(row['FOV'], True)
                for layer in (self.points, self.marker, self.mask_layer, self.image_layer):
                    if layer is not None:
                        self.viewer.layers.remove(layer)
                self.image_layer = self.viewer.add_image(image, name=f"Image: {row['FOV']}")
                self.mask_layer = self.viewer.add_labels(mask, name='Original segmentation', opacity=0.3) if mask is not None else None
                if self.mask_layer is not None:
                    self.mask_layer.editable = False
                self.local_indices = [i for i, r in enumerate(self.rows) if r['FOV'] == row['FOV']]
                coordinates = [[self.rows[i][k] for k in ('frame_index','best_z','centroid_y','centroid_x')] for i in self.local_indices]
                self.points = self.viewer.add_points(np.array(coordinates), name='Click nucleus centroid', size=10, out_of_slice_display=False)
                self.points.editable = False
                self.points.mouse_drag_callbacks.append(self.image_click)
                self.marker = self.viewer.add_points(np.empty((0,4)), name='Selected nucleus', size=24, face_color='transparent', border_color='white', border_width=0.15)
                self.marker.editable = False
                self.fov = row['FOV']
            self.index = index
            self.marker.data = np.array([[row[k] for k in ('frame_index','best_z','centroid_y','centroid_x')]])
            self.viewer.dims.set_point(0, row['frame_index'])
            self.viewer.dims.set_point(1, row['best_z'])
            self.viewer.camera.center = (row['best_z'], row['centroid_y'], row['centroid_x'])
            self.viewer.layers.selection.active = self.points
            d = self.store.current(row['detection_id'])
            self.reason.setCurrentIndex(REASONS.index(d['reason'])+1 if d['reason'] else 0)
            self.note.setText(d['note'])
            self.info.setText(f"{index+1}/{len(self.rows)} • {row['nucleus_id']} • {row['condition']} • FOV {row['FOV']}\n"
                f"{row['time_min']} min • frame {row['frame_index']} • z {row['best_z']} • {row['area_um2']} µm²\nState: {d['state']}")
            self.draw_plot()
        except Exception as exc:
            QMessageBox.critical(self, 'Cannot display detection', str(exc))

    def image_click(self, layer, event):
        if event.button != 1:
            return
        value = layer.get_value(event.position, view_direction=event.view_direction,
                                dims_displayed=list(event.dims_displayed), world=True)
        if value is not None:
            self.select(self.local_indices[int(value)])

    def decide(self, state):
        try:
            reason = self.reason.currentText() if self.reason.currentIndex() else ''
            self.store.decide(self.rows[self.index]['detection_id'], state, reason, self.note.text(), self.reviewer.text())
            self.select(self.index)
        except Exception as exc:
            QMessageBox.warning(self, 'Decision not saved', str(exc))

    def show_history(self):
        events = self.store.history(self.rows[self.index]['detection_id'])
        text = '\n\n'.join(f"#{e['event_id']} {e['timestamp_utc']} — {e['reviewer']}\n{e['old_state']} → {e['state']} | {e['reason']}\n{e['note']}" for e in events)
        QMessageBox.information(self, 'Review history', text or 'No decisions yet.')

    def export(self):
        parent = QFileDialog.getExistingDirectory(self, 'Choose parent folder for new snapshot')
        if parent:
            from pathlib import Path
            dest = Path(parent) / datetime.now().strftime('curation-%Y%m%d-%H%M%S-%f')
            try:
                count = export_examples(self.cfg, self.rows, self.store, self.images, dest)
                QMessageBox.information(self, 'Export complete', f'{count} labeled examples exported to\n{dest}')
            except Exception as exc:
                QMessageBox.critical(self, 'Export failed', str(exc))


def launch(cfg, rows, store, images):
    viewer = napari.Viewer(title='Nuclear Segmentation Curator')
    widget = Curator(viewer, cfg, rows, store, images)
    viewer.window.add_dock_widget(widget, area='right', name='Curation')
    napari.run()
