import json
import os
import numpy as np
import pandas as pd
import pytest
import tifffile
from nuclear_curator import curate, resume_curation
from nuclear_curator.core import valid_axes


def inputs():
    image = np.arange(3*2*12*14, dtype='uint16').reshape(3, 2, 12, 14)  # ZCYX
    mask = np.zeros((3, 12, 14), dtype='uint16')
    mask[1, 3:7, 4:9] = 5
    df = pd.DataFrame([dict(nucleus_id='5', condition='c', FOV='F', time_min=0, frame_index=0, best_z=1,
                            centroid_x=6, centroid_y=5, area_um2=2.5, volume_um3=7.0, label_id=5)])
    return df, image, mask


def test_axes_rules():
    for good in ['YX', 'TZYX', 'ZCYX', 'CZYX', 'TCZYX', 'CYX']:
        assert valid_axes(good)
    for bad in ['XY', 'ZYXC', 'ZCCYX', 'ZYCX', None, 'TZC']:
        assert not valid_axes(bad)


def test_multichannel_snapshot_plot_columns_and_export(tmp_path):
    df, image, mask = inputs()
    session = curate(df, {'F': image}, masks={'F': mask}, axes='ZCYX', dataset_id='d',
                     session_dir=tmp_path/'s', channels=['dio', 'centrosome'], colormaps=['green', 'magenta'],
                     plot=dict(x='volume_um3', y='area_um2', x_label='Volume', x_units='µm³'), show=False)
    assert session.images.stack('F').shape == (1, 3, 2, 12, 14)          # TZCYX
    assert session.images.stack('F', True).shape == (1, 3, 12, 14)       # TZYX
    assert session.images.channels('F') == ['dio', 'centrosome']
    assert session.rows[0]['volume_um3'] == 7.0                          # plot column parsed as number
    key = session.rows[0]['detection_id']
    session.store.set_centrosome(key, (0, 2, 4.5, 6.25), session.images.spatial_shape('F'), 'tester')
    session.store.decide(key, 'valid', reviewer='tester')
    assert session.export(tmp_path/'export') == 1
    record = json.loads((tmp_path/'export'/'manifest.jsonl').read_text())
    crop = tifffile.imread(tmp_path/'export'/record['image_crop'])
    y0, x0, y1, x1 = record['crop_bounds_yxyx']
    assert np.array_equal(crop, image[1, :, y0:y1, x0:x1])
    assert record['channels'] == ['dio', 'centrosome']
    assert set(np.unique(tifffile.imread(tmp_path/'export'/record['target_mask']))) == {0, 1}
    session.close()
    resumed = resume_curation(tmp_path/'s'/'project.json', show=False)
    row = resumed.to_dataframe().iloc[0]
    assert row.centrosome_status == 'placed' and row.centrosome_z_index == 2
    resumed.close()


def test_channel_and_plot_validation(tmp_path):
    df, image, mask = inputs()
    with pytest.raises(ValueError, match='one entry per image channel'):
        curate(df, {'F': image}, axes='ZCYX', dataset_id='d', session_dir=tmp_path/'a',
               channels=['only one'], show=False)
    with pytest.raises(ValueError, match='requires a C axis'):
        curate(df, {'F': image[:, 0]}, axes='ZYX', dataset_id='d', session_dir=tmp_path/'b',
               channels=['x'], show=False)
    with pytest.raises(ValueError, match='Missing plot column'):
        curate(df, {'F': image}, axes='ZCYX', dataset_id='d', session_dir=tmp_path/'c',
               plot=dict(x='not_a_column'), show=False)
    with pytest.raises(ValueError, match='Mask and image shapes'):
        curate(df, {'F': image}, masks={'F': mask[:, :5]}, axes='ZCYX', dataset_id='d',
               session_dir=tmp_path/'d', show=False)
    assert not any(p.name in 'abcd' for p in tmp_path.iterdir())


@pytest.mark.skipif(not os.environ.get('QT_QPA_PLATFORM') and not os.environ.get('DISPLAY'),
                    reason='Requires desktop or offscreen Qt')
def test_gui_channel_layers_and_centrosome_marker(tmp_path, monkeypatch):
    import napari
    from types import SimpleNamespace
    from qtpy.QtWidgets import QMessageBox
    from nuclear_curator.gui import Curator
    def fail_dialog(parent, title, text):
        raise AssertionError(f'{title}: {text}')
    monkeypatch.setattr(QMessageBox, 'critical', fail_dialog)
    monkeypatch.setattr(QMessageBox, 'warning', fail_dialog)
    df, image, mask = inputs()
    session = curate(df, {'F': image}, masks={'F': mask}, axes='ZCYX', dataset_id='d',
                     session_dir=tmp_path/'s', channels=['dio', 'centrosome'],
                     plot=dict(x='volume_um3', x_label='Volume', x_units='µm³'), show=False)
    viewer = napari.Viewer(show=False)
    try:
        widget = Curator(viewer, session.cfg, session.rows, session.store, session.images)
        assert [l.name for l in widget.image_layers] == ['dio: F', 'centrosome: F']
        assert widget.image_layers[1].data.shape == (1, 3, 12, 14)
        assert viewer.dims.point[1] == 1
        spot = widget.scatter.points()[0]
        assert tuple(spot.pos()) == (7.0, 2.5) and spot.symbol() == 'o'
        widget.reviewer.setText('tester')
        widget.arm_centrosome(True)
        # Click lands on the second channel layer: still one TZYX point for the selected nucleus.
        widget.centrosome_click(widget.image_layers[1], SimpleNamespace(button=1, position=(0, 2, 4.5, 6.25)))
        assert widget.centrosome_layer.data.tolist() == [[0, 2, 4.5, 6.25]]
        assert widget.scatter.points()[0].symbol() == 'star'
        widget.clear_centrosome()
        assert widget.scatter.points()[0].symbol() == 'o'
    finally:
        viewer.close()
        session.close()
