"""Headless Qt integration test: run with QT_QPA_PLATFORM=offscreen."""
import os
import pytest
import numpy as np

pytestmark = pytest.mark.skipif(not os.environ.get('QT_QPA_PLATFORM') and not os.environ.get('DISPLAY'), reason='Requires desktop or offscreen Qt')


def test_linked_selection_and_decision(tmp_path, monkeypatch):
    import napari
    from qtpy.QtWidgets import QApplication, QMessageBox
    from nuclear_curator.demo import create_demo
    from nuclear_curator.core import load_project, resolve, Store
    from nuclear_curator.images import Images
    from nuclear_curator.gui import Curator
    from types import SimpleNamespace
    def fail_dialog(parent, title, text):
        raise AssertionError(f'{title}: {text}')
    monkeypatch.setattr(QMessageBox, 'critical', fail_dialog)
    monkeypatch.setattr(QMessageBox, 'warning', fail_dialog)
    app = QApplication.instance() or QApplication([])
    cfg, rows = load_project(create_demo(tmp_path/'demo'))
    store = Store(resolve(cfg,cfg['database']), cfg, rows)
    viewer = napari.Viewer(show=False)
    try:
        widget = Curator(viewer,cfg,rows,store,Images(cfg))
        widget.select(10)
        assert widget.fov == 'A02'
        assert viewer.dims.point[:2] == (0,1)
        assert widget.marker.data[0, -2:].tolist() == [40,85]
        # Feed an actual image-space hit through the same callback used by mouse input.
        event = SimpleNamespace(button=1,position=(0,1,30,30),view_direction=None,dims_displayed=(2,3))
        widget.image_click(widget.points,event)
        assert widget.index == 9
        selected = [p for p in widget.scatter.points() if p.data() == 9][0]
        widget.scatter.sigClicked.emit(widget.scatter,np.array([selected], dtype=object),None)
        assert widget.index == 9
        # Same plot position across FOVs returns multiple SpotItems in an ndarray.
        widget.select(0)
        spots = {p.data(): p for p in widget.scatter.points()}
        widget.scatter.sigClicked.emit(widget.scatter, np.array([spots[9], spots[0]], dtype=object), None)
        assert widget.index == 9
        widget.scatter.sigClicked.emit(widget.scatter, np.array([], dtype=object), None)
        assert widget.index == 9
        widget.reviewer.setText('Qt tester')
        widget.decide('valid')
        assert store.current(rows[9]['detection_id'])['state'] == 'valid'
        widget.select(7)
        assert widget.fov == 'A01'
        assert viewer.dims.point[:2] == (2,1)
        assert len(store.history(rows[9]['detection_id'])) == 1
    finally:
        viewer.close()
        store.close()
        app.processEvents()


def test_notebook_nonblocking_launch(tmp_path, monkeypatch):
    import napari
    import pandas as pd
    from nuclear_curator import curate
    viewer_class=napari.Viewer
    monkeypatch.setattr(napari,'Viewer',lambda **kwargs: viewer_class(show=False,**kwargs))
    def forbidden_run():
        raise AssertionError('Notebook entry point must not start a blocking event loop')
    monkeypatch.setattr(napari,'run',forbidden_run)
    df=pd.DataFrame([dict(nucleus_id='a',condition='test',FOV='A',time_min=0,
        frame_index=0,best_z=0,centroid_x=4,centroid_y=4,area_um2=5)])
    session=curate(df,{'A':np.ones((10,10))},axes='YX',dataset_id='test',session_dir=tmp_path/'session')
    try:
        session.widget.reviewer.setText('notebook tester')
        session.widget.decide('valid')
        assert session.to_dataframe().iloc[0].curation_state == 'valid'
    finally:
        session.close()
