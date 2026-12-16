"""Versioned snapshot exports; original predictions are not corrected ground truth."""
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import tifffile
from .core import resolve


def export_examples(cfg, rows, store, images, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    size = cfg.get('crop_size', 64)
    manifest = []
    hashes = {}
    # Freeze decision metadata before image IO.
    with store.db:
        store.db.execute('BEGIN')
        decisions = {r['detection_id']: store.current(r['detection_id']) for r in rows}
        histories = {r['detection_id']: store.history(r['detection_id']) for r in rows}
        centrosomes = {r['detection_id']: store.centrosome(r['detection_id']) for r in rows}
        centro_history = {r['detection_id']: store.centrosome_history(r['detection_id']) for r in rows}
    try:
        for row in rows:
            key = row['detection_id']
            decision = decisions[key]
            if decision['state'] not in ('valid', 'invalid'):
                continue
            images.validate(row)
            plane = images.plane(row)
            x, y = int(round(row['centroid_x'])), int(round(row['centroid_y']))
            y0, x0 = max(0, y-size//2), max(0, x-size//2)
            y1, x1 = min(plane.shape[-2], y+size-size//2), min(plane.shape[-1], x+size-size//2)
            folder = destination / key
            folder.mkdir()
            # Multichannel sources export a CYX crop; scalar sources keep the YX crop.
            tifffile.imwrite(folder / 'image.tif', plane[..., y0:y1, x0:x1])
            mask = images.plane(row, True)
            label = row.get('label_id')
            mask_present = False
            if mask is not None:
                crop = mask[y0:y1, x0:x1]
                tifffile.imwrite(folder / 'instance_labels.tif', crop)
                if label not in (None, ''):
                    binary = (crop == label).astype('uint8')
                    mask_present = bool(binary.any())
                    tifffile.imwrite(folder / 'target_mask.tif', binary)
            source = cfg['sources'][row['FOV']]
            references = {}
            for kind in ('image', 'mask'):
                if source.get(kind):
                    path = resolve(cfg, source[kind])
                    if str(path) not in hashes:
                        h = hashlib.sha256()
                        with path.open('rb') as f:
                            for block in iter(lambda: f.read(1024 * 1024), b''):
                                h.update(block)
                        hashes[str(path)] = h.hexdigest()
                    references[kind] = dict(path=str(path), sha256=hashes[str(path)])
            centro = centrosomes[key]
            relative = [centro['x_px']-x0, centro['y_px']-y0] if centro['status'] == 'placed' else None
            inside = bool(relative is not None and centro['z_index'] == row['best_z'] and
                          x0 <= centro['x_px'] < x1 and y0 <= centro['y_px'] < y1)
            record = dict(schema_version=2, centrosome=centro,
                          centrosome_history=centro_history[key], centrosome_in_crop_xy=relative,
                          centrosome_visible_in_image_crop=inside, dataset_id=cfg['dataset_id'], detection=row,
                          decision=decision, audit_history=histories[key], model=cfg.get('model', {}),
                          source=references, source_axes=source['axes'], channels=images.channels(row['FOV']),
                          upstream_reference=source.get('upstream_reference'),
                          crop_bounds_yxyx=[y0, x0, y1, x1], crop_origin_xy=[x0,y0],
                          centroid_in_crop_xy=[row['centroid_x']-x0,row['centroid_y']-y0],
                          image_crop=f'{key}/image.tif',
                          instance_mask=f'{key}/instance_labels.tif' if mask is not None else None,
                          target_mask=f'{key}/target_mask.tif' if mask is not None and label not in (None,'') else None,
                          target_label_present=mask_present, mask_role='original_prediction_not_corrected_ground_truth',
                          split_group=f"{cfg['dataset_id']}:{row['FOV']}")
            (folder / 'metadata.json').write_text(json.dumps(record, indent=2))
            manifest.append(record)
        (destination / 'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest))
        (destination / 'export.json').write_text(json.dumps(dict(schema_version=2, count=len(manifest),
            exported_at=datetime.now(timezone.utc).isoformat(), config=cfg), indent=2))
        with (destination / 'curated_detections.csv').open('w', newline='') as f:
            centro_fields = ('status','x_px','y_px','z_index','frame_index','reviewer','timestamp_utc','event_id')
            fields = list(rows[0]) + ['curation_state', 'curation_reason', 'curation_review_state', 'curation_reviewed', 'curation_included'] + ['centrosome_'+k for k in centro_fields]
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for row in rows:
                d = decisions[row['detection_id']]
                writer.writerow(dict(row, curation_state=d['effective_state'], curation_reason=d['reason'],
                    curation_review_state=d['state'], curation_reviewed=d['reviewed'], curation_included=d['included'],
                    **{'centrosome_'+k: centrosomes[row['detection_id']].get(k) for k in centro_fields}))
        (destination / 'centrosome_annotations.jsonl').write_text(''.join(json.dumps(dict(
            detection_id=r['detection_id'], nucleus_id=r['nucleus_id'], FOV=r['FOV'],
            frame_index=r['frame_index'], source_frame_index=r.get('source_frame_index', r['frame_index']),
            centrosome=centrosomes[r['detection_id']], history=centro_history[r['detection_id']]))+'\n' for r in rows))
        (destination / 'COMPLETE').write_text('Export completed successfully.\n')
    except Exception:
        (destination / 'INCOMPLETE').write_text('Export failed. Do not use this snapshot for training.\n')
        raise
    return len(manifest)
