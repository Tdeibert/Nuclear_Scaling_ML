# Schema version 1

CSV required columns:

| Column | Meaning |
| --- | --- |
| nucleus_id | Nonempty opaque string, preserved including leading zeros |
| condition | Experimental condition string |
| FOV | Exact key in config.sources |
| time_min | Nonnegative finite physical acquisition time |
| frame_index | Zero-based nonnegative integer image time index |
| best_z | Zero-based nonnegative integer image z index |
| centroid_x / centroid_y | Finite nonnegative pixel coordinates |
| area_um2 | Finite nonnegative calibrated area |
| label_id (optional) | Positive integer instance-mask value; background is 0 |

Example:

```csv
nucleus_id,condition,FOV,time_min,frame_index,best_z,centroid_x,centroid_y,area_um2,label_id
n001,control,FOV_001,10,1,4,120.5,82.3,210.8,17
```

Detection identity is SHA-256 of the JSON list `[dataset_id, FOV, frame_index, nucleus_id]`. A tracked nucleus may reappear at another frame. Same-frame duplicate identities are rejected, even if z differs. Different segmentation runs require distinct dataset IDs and databases.

SQLite tables:

- `metadata(key PRIMARY KEY, value)`: schema version and frozen dataset/source/model metadata.
- `detections(id PRIMARY KEY, payload)`: immutable original imported row, including extra columns.
- `decisions(event_id INTEGER PRIMARY KEY AUTOINCREMENT, detection_id FOREIGN KEY, timestamp_utc, reviewer, old_state, state, reason, note)`: append-only event log. Latest event per detection is current state; no event means unreviewed.

The application validates `state ∈ {unreviewed,valid,invalid,uncertain}` and reason against its vocabulary. Invalid/uncertain require a reason. SQLite triggers block UPDATE/DELETE of detections and events; imports and decisions are transactional. This protects against accidental edits through the app, not a database administrator who removes triggers. Raw rows remain even if a later CSV omits them; the GUI/export operate on rows in the currently loaded CSV.

Export JSONL has one object per valid/invalid detection. Source SHA-256 identifies bytes at export time. Each record includes `schema_version`, `dataset_id`, `detection`, `decision`, `audit_history`, `model`, `source`, `source_axes`, `crop_bounds_yxyx` (exclusive upper bounds), `crop_origin_xy`, `centroid_in_crop_xy`, relative asset paths, `target_label_present`, `mask_role`, and `split_group`. Null mask paths mean unavailable, never a fabricated empty mask.

## Centrosome extension (app 0.2.0; export schema 2)

`centrosome_events(event_id, detection_id, timestamp_utc, reviewer, action, frame_index, z_index, y_px, x_px)` is append-only. `action` is set or clear; clear has null coordinates. No event means unannotated. Latest set means placed; latest clear means cleared. One point is associated with a detection ID (which already includes FOV/frame/nucleus). Old databases are extended on opening; the original detection/review tables are unchanged. Export schema 2 adds annotations and history.
