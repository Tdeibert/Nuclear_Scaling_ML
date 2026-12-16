import getpass
from datetime import datetime
import numpy as np
import napari
import pyqtgraph as pg
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QLineEdit, QMessageBox, QFileDialog)
from .core import REASONS, resolve, plot_settings
from .export import export_examples

COLORS = dict(unreviewed='#91c5aa', valid='#36bd83', invalid='#ee6171', uncertain='#edbe51')


class Curator(QWidget):
    def __init__(self, viewer, cfg, rows, store, images):
        super().__init__()
        self.viewer, self.cfg, self.rows, self.store, self.images = viewer, cfg, rows, store, images
        self.index, self.fov = 0, None
        self.image_layer = self.mask_layer = self.points = self.marker = None
        self.centrosome_layer = None
        self.image_layers = []
        self.plot_cfg = plot_settings(cfg)
        layout = QVBoxLayout(self)
        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', self.plot_cfg['x_label'], units=self.plot_cfg['x_units'] or None)
        self.plot.setLabel('left', self.plot_cfg['y_label'], units=self.plot_cfg['y_units'] or None)
        self.plot.setMinimumSize(420, 280)
        self.scatter = pg.ScatterPlotItem()
        self.plot.addItem(self.scatter)
        self.scatter.sigClicked.connect(lambda item, points, event: self.select(int(points[0].data())) if len(points) > 0 else None)
        layout.addWidget(self.plot)
        layout.addWidget(QLabel('Pale green: valid by default   Green: confirmed valid   Red: invalid   Gold: uncertain\n'
                                '● no centrosome   ★ centrosome placed'))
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
                         [('Uncertain [U]', 'uncertain'), ('Restore default valid [R]', 'unreviewed')] ]:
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
        self.centrosome_info = QLabel()
        self.centrosome_info.setWordWrap(True)
        layout.addWidget(self.centrosome_info)
        self.place_button = QPushButton('Place / replace centrosome [C]')
        self.place_button.setCheckable(True)
        self.place_button.clicked.connect(self.arm_centrosome)
        layout.addWidget(self.place_button)
        bar = QHBoxLayout()
        for title, callback in [('Go to centrosome', self.goto_centrosome), ('Clear centrosome', self.clear_centrosome)]:
            button = QPushButton(title)
            button.clicked.connect(callback)
            bar.addWidget(button)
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
        viewer.bind_key('c', lambda v: self.arm_centrosome(not self.place_button.isChecked()), overwrite=True)
        self.select(0)

    def draw_plot(self):
        spots = []
        for i, row in enumerate(self.rows):
            state = self.store.current(row['detection_id'])['state']
            placed = self.store.centrosome(row['detection_id'])['status'] == 'placed'
            spots.append(dict(pos=(row[self.plot_cfg['x']], row[self.plot_cfg['y']]), data=i,
                brush=COLORS[state], symbol='star' if placed else 'o',
                size=(18 if placed else 14) if i == self.index else (12 if placed else 8),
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
                for layer in (self.centrosome_layer, self.points, self.marker, self.mask_layer, *self.image_layers):
                    if layer is not None:
                        self.viewer.layers.remove(layer)
                names = self.images.channels(row['FOV'])
                if names is None:
                    self.image_layers = [self.viewer.add_image(image, name=f"Image: {row['FOV']}")]
                else:
                    # One additive layer per channel; each layer is TZYX like a scalar source.
                    colormaps = self.cfg['sources'][row['FOV']].get('colormaps') or [
                        ('green', 'magenta', 'cyan', 'yellow', 'red', 'blue')[i % 6] for i in range(len(names))]
                    self.image_layers = list(self.viewer.add_image(image, channel_axis=2, blending='additive',
                        name=[f"{n}: {row['FOV']}" for n in names], colormap=list(colormaps)))
                self.image_layer = self.image_layers[0]
                for layer in self.image_layers:
                    layer.mouse_drag_callbacks.append(self.centrosome_click)
                self.centrosome_layer = self.viewer.add_points(np.empty((0,4)), name="Centrosome — selected nucleus", size=14, symbol="cross", face_color="cyan", border_color="cyan", out_of_slice_display=False)
                self.centrosome_layer.editable = False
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
            self.place_button.setChecked(False)
            self.index = index
            self.marker.data = np.array([[row[k] for k in ('frame_index','best_z','centroid_y','centroid_x')]])
            self.viewer.dims.set_point(0, row['frame_index'])
            self.viewer.dims.set_point(1, row['best_z'])
            self.viewer.camera.center = (row['best_z'], row['centroid_y'], row['centroid_x'])
            self.viewer.layers.selection.active = self.points
            d = self.store.current(row['detection_id'])
            self.reason.setCurrentIndex(REASONS.index(d['reason'])+1 if d['reason'] else 0)
            self.note.setText(d['note'])
            extra = ''.join(f" • {row[self.plot_cfg[k]]:.4g} {self.plot_cfg[k+'_units']}" for k in ('x', 'y')
                            if self.plot_cfg[k] not in ('time_min', 'area_um2'))
            self.info.setText(f"{index+1}/{len(self.rows)} • {row['nucleus_id']} • {row['condition']} • FOV {row['FOV']}\n"
                f"{row['time_min']} min • frame {row['frame_index']} • z {row['best_z']} • {row['area_um2']:.4g} µm²{extra}\nState: {d['effective_state']} ({'reviewed' if d['reviewed'] else 'default; not manually reviewed'})")
            self.draw_plot()
            self.refresh_centrosome()
        except Exception as exc:
            QMessageBox.critical(self, 'Cannot display detection', str(exc))

    def refresh_centrosome(self):
        point = self.store.centrosome(self.rows[self.index]['detection_id'])
        if point['status'] == 'placed':
            self.centrosome_layer.data = np.array([[point[k] for k in ('frame_index','z_index','y_px','x_px')]])
            self.centrosome_info.setText(f"Centrosome: x={point['x_px']:.2f}, y={point['y_px']:.2f} px; z={point['z_index']} (saved)")
        else:
            self.centrosome_layer.data = np.empty((0,4))
            self.centrosome_info.setText(f"Centrosome: {point['status']}")

    def arm_centrosome(self, checked):
        self.place_button.setChecked(checked)
        if checked:
            self.viewer.layers.selection.active = self.image_layer
            self.centrosome_info.setText('Click the centrosome in the image to save. Choose its z plane first. Press C again to cancel.')
        else:
            self.viewer.layers.selection.active = self.points
            self.refresh_centrosome()

    def centrosome_click(self, layer, event):
        if not self.place_button.isChecked() or event.button != 1:
            return
        try:
            if self.viewer.dims.ndisplay != 2 or tuple(self.viewer.dims.displayed) != (2,3):
                raise ValueError('Place points in the 2D XY view')
            position = layer.world_to_data(event.position)
            self.store.set_centrosome(self.rows[self.index]['detection_id'], position,
                shape=layer.data.shape, reviewer=self.reviewer.text())
            self.arm_centrosome(False)
            self.draw_plot()
        except Exception as exc:
            QMessageBox.warning(self, 'Centrosome not saved', str(exc))

    def clear_centrosome(self):
        try:
            self.store.set_centrosome(self.rows[self.index]['detection_id'], None, reviewer=self.reviewer.text())
            self.arm_centrosome(False)
            self.draw_plot()
        except Exception as exc:
            QMessageBox.warning(self, 'Centrosome not cleared', str(exc))

    def goto_centrosome(self):
        point = self.store.centrosome(self.rows[self.index]['detection_id'])
        if point['status'] == 'placed':
            self.viewer.dims.set_point(0, point['frame_index'])
            self.viewer.dims.set_point(1, point['z_index'])
            self.viewer.camera.center = (point['z_index'], point['y_px'], point['x_px'])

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
        points = self.store.centrosome_history(self.rows[self.index]['detection_id'])
        text += '\n\nCentrosome history:\n' + '\n'.join(
            f"#{p['event_id']} {p['timestamp_utc']} {p['reviewer']}: {p['action']} x={p['x_px']}, y={p['y_px']}, z={p['z_index']}" for p in points)
        QMessageBox.information(self, 'Review history', text)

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
