import csv
import json
from pathlib import Path
import numpy as np


def create_demo(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    rows, sources = [], {}
    yy, xx = np.mgrid[:128, :128]
    for fov in ('A01', 'A02'):
        image = rng.normal(100, 8, (3, 3, 128, 128)).astype('float32')
        masks = np.zeros(image.shape, dtype='uint16')
        for t in range(3):
            for n, (x, y) in enumerate([(30,30), (85,40), (55,90)], 1):
                radius = 8 + n + t
                region = (xx-x)**2 + (yy-y)**2 < radius**2
                for z in range(3):
                    image[t,z][region] += 150 / (1+abs(z-1))
                    masks[t,z][region] = n
                rows.append(dict(nucleus_id=f'n{n}', condition='demo', FOV=fov,
                    time_min=t*10, frame_index=t, best_z=1, centroid_x=x, centroid_y=y,
                    area_um2=float(region.sum())*0.25, label_id=n))
        np.save(directory/f'{fov}.npy', image)
        np.save(directory/f'{fov}-labels.npy', masks)
        sources[fov] = dict(image=f'{fov}.npy', mask=f'{fov}-labels.npy', axes='TZYX')
    with (directory/'detections.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = dict(dataset_id='synthetic-demo-v1', detections='detections.csv', database='curation.sqlite',
        crop_size=64, model=dict(name='synthetic-generator', version='1', weights_sha256=None), sources=sources)
    (directory/'project.json').write_text(json.dumps(config, indent=2))
    return directory/'project.json'
