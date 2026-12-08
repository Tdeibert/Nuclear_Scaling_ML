import json
import sqlite3
import numpy as np
import pytest
import tifffile
from nuclear_curator.demo import create_demo
from nuclear_curator.core import load_project, resolve, Store
from nuclear_curator.images import Images
from nuclear_curator.export import export_examples


@pytest.fixture
def project(tmp_path):
    config = create_demo(tmp_path/'demo')
    cfg, rows = load_project(config)
    store = Store(resolve(cfg,cfg['database']),cfg,rows)
    yield cfg, rows, store, Images(cfg)
    store.close()


def test_audit_restore_and_persistence(project):
    cfg, rows, store, images = project
    key = rows[0]['detection_id']
    store.decide(key,'invalid','merged nuclei','touching','reviewer')
    store.decide(key,'unreviewed',reviewer='reviewer')
    assert store.current(key)['state'] == 'unreviewed'
    assert [e['state'] for e in store.history(key)] == ['invalid','unreviewed']
    with pytest.raises(sqlite3.IntegrityError):
        store.db.execute('DELETE FROM detections')
    store.db.rollback()
    with pytest.raises(sqlite3.IntegrityError):
        store.db.execute("UPDATE decisions SET state='valid'")
    store.db.rollback()
    second = Store(resolve(cfg,cfg['database']),cfg,rows)
    assert len(second.history(key)) == 2
    second.close()


def test_export_alignment_and_provenance(project,tmp_path):
    cfg, rows, store, images = project
    store.decide(rows[0]['detection_id'],'valid',reviewer='tester')
    store.decide(rows[1]['detection_id'],'invalid','no nucleus',reviewer='tester')
    store.decide(rows[2]['detection_id'],'uncertain','poor focus',reviewer='tester')
    dest = tmp_path/'export'
    assert export_examples(cfg,rows,store,images,dest) == 2
    entries = [json.loads(s) for s in (dest/'manifest.jsonl').read_text().splitlines()]
    for e in entries:
        y0,x0,y1,x1 = e['crop_bounds_yxyx']
        assert np.array_equal(tifffile.imread(dest/e['image_crop']), images.plane(e['detection'])[y0:y1,x0:x1])
        assert set(np.unique(tifffile.imread(dest/e['target_mask']))) <= {0,1}
        assert len(e['source']['image']['sha256']) == 64
        assert e['audit_history'][-1]['state'] == e['decision']['state']
    assert (dest/'COMPLETE').exists()
    with pytest.raises(FileExistsError):
        export_examples(cfg,rows,store,images,dest)


def test_identity_validation_and_immutability(project):
    cfg, rows, store, images = project
    assert len({r['detection_id'] for r in rows}) == len(rows)
    for row in rows:
        images.validate(row)
    with pytest.raises(ValueError):
        store.decide(rows[0]['detection_id'],'invalid',reviewer='tester')
    changed = [dict(r) for r in rows]
    changed[0]['area_um2'] += 1
    with pytest.raises(ValueError, match='Detection changed'):
        Store(resolve(cfg,cfg['database']),cfg,changed)
    bad = dict(rows[0],best_z=999)
    with pytest.raises(ValueError,match='bounds'):
        images.validate(bad)


def test_missing_masks_are_explicit(project,tmp_path):
    cfg, rows, store, images = project
    cfg['sources']['A01'].pop('mask')
    images = Images(cfg)
    store.decide(rows[0]['detection_id'],'valid',reviewer='tester')
    export_examples(cfg,rows,store,images,tmp_path/'out')
    e = json.loads((tmp_path/'out'/'manifest.jsonl').read_text())
    assert e['target_mask'] is None


def test_duplicate_rows_rejected(tmp_path):
    config = create_demo(tmp_path/'demo')
    csv_path = config.parent/'detections.csv'
    lines = csv_path.read_text().splitlines()
    csv_path.write_text('\n'.join(lines+[lines[1]])+'\n')
    with pytest.raises(ValueError,match='Duplicate detection'):
        load_project(config)


@pytest.mark.parametrize('axes,shape', [('YX',(9,11)),('ZYX',(2,9,11)),('TYX',(3,9,11)),('TZYX',(3,2,9,11))])
def test_explicit_axes(tmp_path,axes,shape):
    np.save(tmp_path/'image.npy',np.zeros(shape,dtype='uint16'))
    images = Images({'_base':str(tmp_path),'sources':{'f':{'image':'image.npy','axes':axes}}})
    assert images.stack('f').shape == (3 if 'T' in axes else 1,2 if 'Z' in axes else 1,9,11)
