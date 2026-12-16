import pandas as pd
import numpy as np
from nuclear_curator import curate, resume_curation


def test_default_valid_restore_and_training_labels(tmp_path):
    df=pd.DataFrame([dict(nucleus_id=str(i),condition='c',FOV='A',time_min=i,
        frame_index=0,best_z=0,centroid_x=4,centroid_y=4,area_um2=5) for i in range(4)])
    session=curate(df,{'A':np.zeros((10,10))},axes='YX',dataset_id='d',session_dir=tmp_path/'s',show=False)
    result=session.to_dataframe()
    assert result.curation_included.all()
    assert (result.curation_state=='valid').all()
    assert not result.curation_reviewed.any()
    ids=[r['detection_id'] for r in session.rows]
    session.store.decide(ids[1],'invalid','merged nuclei',reviewer='tester')
    session.store.decide(ids[2],'uncertain','poor focus',reviewer='tester')
    session.store.decide(ids[3],'valid',reviewer='tester')
    assert session.to_dataframe().curation_included.tolist()==[True,False,False,True]
    assert session.export(tmp_path/'export')==2  # only explicit valid and invalid training labels
    exported=pd.read_csv(tmp_path/'export'/'curated_detections.csv')
    assert exported.curation_included.tolist()==[True,False,False,True]
    session.store.decide(ids[1],'unreviewed',reviewer='tester')
    assert session.to_dataframe().curation_included.tolist()==[True,True,False,True]
    assert len(session.store.history(ids[1]))==2
    session.close()
    resumed=resume_curation(tmp_path/'s'/'project.json',show=False)
    assert resumed.to_dataframe().curation_included.tolist()==[True,True,False,True]
    resumed.close()
