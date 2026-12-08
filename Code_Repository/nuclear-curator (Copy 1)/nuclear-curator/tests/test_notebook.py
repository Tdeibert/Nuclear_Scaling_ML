import json
import numpy as np
import pandas as pd
import pytest
from nuclear_curator import curate, resume_curation


def inputs():
    df = pd.DataFrame([dict(nucleus_id='001',condition='control',FOV='A',time_min=0,
        frame_index=0,best_z=0,centroid_x=4,centroid_y=4,area_um2=12,label_id=1)])
    return df, np.arange(100,dtype='uint16').reshape(10,10)


def test_snapshot_resume_and_export(tmp_path):
    df, image = inputs()
    original = df.copy(deep=True)
    session = curate(df, {'A':image}, axes='YX',dataset_id='test',session_dir=tmp_path/'session',
        masks={'A':np.ones_like(image)},source_references={'A':{'image':'original.tif','channel':1}},show=False)
    assert session.to_dataframe().iloc[0].nucleus_id == '001'
    image[:] = 0
    assert session.images.plane(session.rows[0])[4,4] == 44
    session.store.decide(session.rows[0]['detection_id'],'invalid','merged nuclei',reviewer='test')
    assert session.to_dataframe().iloc[0].curation_state == 'invalid'
    pd.testing.assert_frame_equal(df,original)
    assert session.export(tmp_path/'export') == 1
    record=json.loads((tmp_path/'export'/'manifest.jsonl').read_text())
    assert record['upstream_reference']['channel'] == 1
    session.close()
    session.close()
    with pytest.raises(RuntimeError): session.to_dataframe()
    resumed=resume_curation(tmp_path/'session'/'project.json',show=False)
    assert resumed.to_dataframe().iloc[0].curation_state == 'invalid'
    resumed.close()


def test_reruns_and_changed_arrays(tmp_path):
    df,image=inputs()
    args=dict(axes='YX',dataset_id='test',session_dir=tmp_path/'session',show=False)
    curate(df,{'A':image},**args).close()
    curate(df,{'A':image},**args).close()
    image[0,0]=99
    with pytest.raises(ValueError,match='inputs changed'):
        curate(df,{'A':image},**args)
    assert not list(tmp_path.glob('.curator-*'))


def test_invalid_input_leaves_no_session(tmp_path):
    df,image=inputs()
    df.loc[0,'best_z']=100
    with pytest.raises(ValueError,match='bounds'):
        curate(df,{'A':image},axes='YX',dataset_id='test',session_dir=tmp_path/'session',show=False)
    assert not (tmp_path/'session').exists()
