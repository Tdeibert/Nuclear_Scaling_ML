import json
import sqlite3
import numpy as np
import pandas as pd
import pytest
from nuclear_curator import curate, resume_curation


def test_centrosome_persistence_export_and_clear(tmp_path):
    df = pd.DataFrame([dict(nucleus_id='a',condition='c',FOV='F',time_min=1,
        frame_index=0,best_z=0,centroid_x=4,centroid_y=4,area_um2=10)])
    session = curate(df,{'F':np.zeros((2,12,12))},axes='ZYX',dataset_id='d',session_dir=tmp_path/'s',show=False)
    key=session.rows[0]['detection_id']
    store=session.store
    assert store.centrosome(key)['status']=='unannotated'
    for bad in [(1,0,2,2),(0,0,float('nan'),2),(0,2,2,2),(0,0,2,12)]:
        with pytest.raises(ValueError): store.set_centrosome(key,bad,(1,2,12,12),'tester')
    store.set_centrosome(key,(0,1,3.25,5.5),(1,2,12,12),'tester')
    assert session.to_dataframe().iloc[0].centrosome_x_px==5.5
    store.decide(key,'valid',reviewer='tester')
    session.export(tmp_path/'export')
    record=json.loads((tmp_path/'export'/'manifest.jsonl').read_text())
    assert record['centrosome']['z_index']==1
    assert not record['centrosome_visible_in_image_crop']  # different plane from nucleus
    assert len(record['centrosome_history'])==1
    store.set_centrosome(key,(0,0,4,6),(1,2,12,12),'corrector')
    store.set_centrosome(key,None,reviewer='tester')
    assert store.centrosome(key)['x_px'] is None
    assert len(store.centrosome_history(key))==3
    with pytest.raises(sqlite3.IntegrityError): store.db.execute('DELETE FROM centrosome_events')
    store.db.rollback()
    session.close()
    resumed=resume_curation(tmp_path/'s'/'project.json',show=False)
    assert resumed.to_dataframe().iloc[0].centrosome_status=='cleared'
    assert len(resumed.store.centrosome_history(key))==3
    resumed.close()
