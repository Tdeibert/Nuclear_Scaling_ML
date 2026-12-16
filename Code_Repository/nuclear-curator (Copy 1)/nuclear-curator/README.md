# Nuclear Segmentation Curator

A standalone Python/napari MVP for reviewing nuclear scaling detections against microscopy images. The PyQtGraph area-vs-time plot and image centroids share a stable detection identity. All review actions are saved immediately in a dedicated SQLite database; raw CSV detections and segmentation files are never edited.

## Notebook workflow (recommended for pipeline use)

Open `Notebook_Curation.ipynb` using your existing notebook editor and select the app's Python environment. In VS Code choose `.venv/bin/python`. For an existing Jupyter installation, register this environment once from the app folder:

```bash
.venv/bin/python -m ipykernel install --user --name nuclear-curator --display-name "Nuclear Curator"
```

The notebook must use that kernel on a local desktop. Start with `%gui qt`; `curate(...)` returns without blocking and opens napari separately. No CSV/config preparation is required. Pass the dataframe, NumPy image arrays keyed by string FOV, optional mask arrays, axes, dataset ID and session directory. A model dictionary and per-FOV `source_references` can record original paths, channels and preprocessing.

Inputs are automatically snapshotted to NPY/CSV/config files in the session directory before review. Arrays are read from these snapshots so later notebook edits do not affect decisions or exports. This uses extra disk space and initial IO. Repeated calls accept identical inputs only; changed arrays/table/config need a new session directory. `resume_curation("session/project.json")` resumes saved data without resnapshotting. Keep one session open per database, and call `session.close()` before rerunning its launch cell. Closing only the viewer leaves the session usable for results/export; close and resume to reopen the viewer.

`session.to_dataframe()` returns a fresh table with saved states, reasons, notes, reviewer, event ID and timestamp. Input dataframes are untouched; dataframe indices are not identities. `session.export(new_folder)` uses the same training export pipeline as the GUI, including snapshot hashes and supplied upstream references. Existing standalone projects can also be opened with `resume_curation`.

## Dedicated environment (prepared on this machine)

The app now has its own `.venv/` inside this project. It is isolated from other napari/pipeline environments and uses the tested Python 3.13 dependency versions with PyQt6 as its sole Qt binding.

Launch the included demo without activating anything:

```bash
./run-curator.sh
# Or open your project (paths can be absolute):
./run-curator.sh open /path/to/project.json
```

For manual activation from this directory: `source .venv/bin/activate`.

`requirements-linux-py313.lock` pins all runtime and test packages to the verified versions. To recreate on Linux x86_64 with Python 3.13, run `./setup-environment.sh` in a fresh extracted project. If Python has another executable name, use `CURATOR_PYTHON=/path/to/python3.13 ./setup-environment.sh`. The setup script refuses to overwrite an existing environment. The application is installed editable with `--no-deps` after installing the lock; pip's isolated build tooling is not pinned by this runtime lock.

Do not copy `.venv` between machines or move it with the project; recreate it at the new location. The ZIP excludes it and includes the setup script and lock instead. Other platforms need their own tested lock. Update dependencies deliberately, run the test suite, and regenerate the lock after validation; avoid upgrading packages individually in this environment.

## Alternative installation

Use Python 3.10–3.13 in a desktop session with an OpenGL-capable display. From this project directory:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -e '.[test]'
nuclear-curator demo my-demo-project
nuclear-curator validate my-demo-project/project.json
nuclear-curator open my-demo-project/project.json
```

A ready-made `demo-project/` is also included: run `nuclear-curator open demo-project/project.json`. The demo creates 18 detections over two FOVs, three time points, and three z planes. The output directory must be new. If Qt cannot load its Linux xcb platform plugin, install the Qt/X11 runtime libraries for your distribution; run on a desktop rather than a displayless server.

## Review workflow

Click a scatter point to load its FOV, jump to its zero-based frame and best z, and center its centroid. The white ring marks the selected nucleus. Click an image centroid to select its plot point; the centroid layer is activated automatically. Image selection uses centroid markers, not arbitrary label-mask pixels. All FOVs appear in the plot; coincident points select the first hit, and Next/Previous reaches every detection in CSV order.

Enter your reviewer name. Select a reason when marking invalid or uncertain. Add an optional note, then use a button or a viewer-focused key:

| Key | Action |
| --- | --- |
| A | Valid / accept |
| X | Invalid / exclude |
| U | Uncertain |
| R | Restore default valid (not manually reviewed) |
| N / P | Next / previous |

Keys are scoped to napari's viewer; typing in reviewer/note fields is ordinary text entry. Decisions do not automatically advance. Restore appends a new event and clears the active reason/note; prior events remain available in Show review history. Changing a reason/note requires pressing a decision button to save. Excluded detections remain visible in red. All detections are included by default. Mark invalid or uncertain to exclude them from cleaned analysis. `curation_state` reports the effective state; `curation_review_state` preserves whether you actually reviewed the detection.

## Connect your pipeline

Export your dataframe to CSV (for example `df.to_csv('detections.csv', index=False)`) and create `project.json`. See `sample-project.json` and `schema.md`. Relative paths resolve beside the configuration. The app uses a **separate curation database**, never modifies your pipeline SQLite database, and accepts additional CSV columns as provenance. SQL extraction should be done upstream with your pipeline's own table/query conventions.

Each FOV points to one scalar TIFF or NPY stack, with declared axes `YX`, `ZYX`, `TYX`, or `TZYX`. Channels must be selected upstream. Masks are optional integer instance-label stacks of identical shape and axes. `label_id` maps a detection to a mask instance; it is not assumed to equal `nucleus_id`. TIFF loading is eager; NPY uses memory mapping. The image cache holds two source arrays. Large tiled pyramids, OME-Zarr, multichannel selection, and asynchronous IO are future extensions.

`time_min` is the physical plot coordinate. `frame_index` is a distinct integer array index. `best_z`, frame, and centroid coordinates are zero-based; x/y are pixels in the original uncropped image. `area_um2` is already calibrated upstream. No hidden coordinate conversion or inferred frame mapping occurs. Validate checks columns, identities, finite numeric values, image dimensions, mask type, and bounds before launch.

Use a new dataset ID/database when changing detection measurements, model version, source paths, or source-axis configuration. Existing imported rows and source/model metadata are checked on reopen. Source files should themselves be immutable/versioned; the MVP hashes them at export, not at every launch, so replacing image bytes in place before export is not detected against the original import.

## Centrosome annotation

Select a nucleus, navigate to the centrosome's z plane if needed, and press **C** or **Place / replace centrosome**. Click the image to save one point for that detection. The cyan cross belongs only to the selected nucleus and appears on its recorded z plane. Press C again without clicking to cancel placement. Use **Go to centrosome** to return to the saved plane; **Clear centrosome** appends a removal event. Selecting another nucleus cancels placement. Points are placed only in the 2D XY view at the selected detection's time point; moving to another time cannot accidentally assign it to that nucleus.

Coordinates are zero-based pixels in the supplied image, with fractional x/y retained. The stored z is the clicked plane, not necessarily the nucleus's best z. This version supports one centrosome point per detection/time point, not multiple centrosomes per nucleus. Use the placement control to replace a point; direct marker dragging is disabled so changes always pass through audited saves. A missing point means unannotated or cleared, not a biological claim of absence.

`session.to_dataframe()` now includes `centrosome_status`, `centrosome_x_px`, `centrosome_y_px`, `centrosome_z_index`, `centrosome_frame_index`, reviewer, timestamp and event ID. Coordinates refer to the session image; the Control notebook's `source_frame_index` maps back to the full acquisition. Changes persist independently of valid/invalid review states. Existing databases gain an append-only `centrosome_events` table on open without modifying detections or earlier review decisions.

Exports include these fields in `curated_detections.csv`, plus `centrosome_annotations.jsonl` for every detection (even unreviewed ones), with the full annotation history. Valid/invalid example metadata also includes the annotation, crop-relative XY and `centrosome_visible_in_image_crop`; that flag is false when the point is outside the crop or on another z plane. The nucleus crop itself remains on best_z. Source image references retain access to the annotated plane.

## Training exports

Use Export training snapshot or:

```bash
nuclear-curator export demo-project/project.json training-snapshot-001
```

Destination must not already exist. Explicitly reviewed valid and invalid examples export as individual folders named by stable detection ID. Each contains:

- `image.tif`: original-intensity 2D crop at the detection's frame and best z.
- `instance_labels.tif`: original instance labels in the crop, if supplied.
- `target_mask.tif`: binary mask for `label_id`, when available.
- `metadata.json`: detection fields, decision/reason/reviewer, complete event history, model metadata, absolute source references and SHA-256 hashes, axes, crop bounds, crop-relative centroid, and split group.

`manifest.jsonl` indexes these files. `curated_detections.csv` includes **all** loaded detections and their current status, including uncertain/unreviewed. `export.json` records the project configuration and timestamp. Use only exports with a `COMPLETE` marker; failures leave `INCOMPLETE` and can be retried in a fresh directory. Border crops are clipped without padding and retain exact bounds. Missing masks are represented by null paths; an absent target label is explicitly flagged.

These are **detection-quality classification labels**. Exported masks are the original predictions, not corrected segmentation ground truth. Invalid merged/artifact examples should not automatically become positive segmentation masks. A future correction/adjudication tool can add separate corrected-mask assets without rewriting these originals. Split training/validation by experiment or FOV (the provided `split_group` is dataset/FOV), not random crops from adjacent time points. Extend grouping across FOVs if biological replicates share an experiment.

## Project layout

```text
src/nuclear_curator/
  core.py       CSV/config validation, stable IDs, SQLite audit store
  images.py     explicit-axis image/mask loading and bounds checking
  gui.py        napari + PyQtGraph linked selection and review controls
  export.py     immutable training snapshot folders and provenance
  demo.py       reproducible synthetic images and detections
  cli.py        demo / validate / open / export commands
schema.md              data contract and SQLite model
sample-project.json    configuration template
tests/                 persistence, export and selection tests
```

## Verification and boundaries

```bash
pytest -q
# Optional displayless Qt integration check:
QT_QPA_PLATFORM=offscreen pytest -q tests/test_gui.py
```

This is a local single-reviewer MVP. SQLite serializes writes and keeps their prior states; no authentication, reviewer adjudication, mask editing, undo deletion, or training engine is included. Export and image loading run synchronously and may pause the interface for large datasets. Back up the configuration, CSV, immutable source images/masks, and curation database together. Additional CSV columns are preserved; decisions are linked by dataset/FOV/frame/nucleus identity, not plot position or dataframe row number.

API references: [napari Points](https://napari.org/stable/api/napari.layers.Points.html), [napari points guide](https://napari.org/stable/howtos/layers/points.html), [PyQtGraph ScatterPlotItem](https://pyqtgraph.readthedocs.io/en/pyqtgraph-0.13.1/graphicsItems/scatterplotitem.html).

Build verification: 14 tests passed (including notebook snapshot persistence, input-change detection, export provenance and nonblocking Qt launch) with Python 3.13, napari 0.6.6, PyQtGraph 0.14.0, and NumPy 2.5.5. Qt selection logic was exercised offscreen; full OpenGL rendering and manual desktop interaction were not verified in the build environment. Third-party deprecation warnings remain.

## Default inclusion (0.2.1)

This reviewer supports outlier removal: no decision means valid for analysis. Existing unreviewed detections are automatically included, without manufacturing review events. Invalid and uncertain detections are excluded. Restore returns to default valid.

Notebook and CSV fields: `curation_state` is effective valid/invalid/uncertain, `curation_review_state` is the original audit state (including unreviewed), `curation_reviewed` distinguishes explicit decisions, and `curation_included` selects cleaned data. Existing raw detections and event history are untouched. In the viewer, pale green indicates default valid and saturated green indicates confirmed valid.

Training crops still require an explicit valid/invalid decision, so uninspected detections do not silently become human-confirmed training labels. The full CSV includes all detections with their inclusion and review fields.

## Multichannel review, custom plot axes and separate-process viewer (0.3.0)

All earlier behavior is unchanged: defaults, keys, review states, centrosome placement, exports and existing projects.

- **Multichannel sources.** `axes` may include one `C` axis before `YX` (for example `ZCYX`). Each channel opens as its own additive napari layer, named by `channels=[...]` and colored by `colormaps=[...]` in `curate()`, or by the same keys per source in `project.json`. Masks use the same axes without `C`. A centrosome click works on any channel layer. Training crops from multichannel sources are exported as `CYX`, and `metadata.json` records `channels`.
- **Plot axes.** `curate(..., plot=dict(x='volume_um3', y='area_um2', x_label=..., x_units=..., y_label=..., y_units=...))` chooses which detection columns are plotted. This helps single-time-point data, where time on the x axis is degenerate. Plot columns must be finite numbers. Defaults remain time versus area.
- **Centrosome status in the plot.** Detections with a saved centrosome are drawn as ★; others stay ●. The colors still show review state.
- **Separate-process viewer.** `open_in_separate_process(project, env=...)` runs `nuclear-curator open project.json` in a child process. A native Qt/OpenGL crash then cannot kill the notebook kernel, and no `%gui qt` is needed. Read results at any time with `resume_curation(project, show=False).to_dataframe()`. Use `env=dict(QT_XCB_GL_INTEGRATION='xcb_egl')` on workstations where the NVIDIA GLX path crashes.

Tests: `tests/test_multichannel.py`. The full suite (21 tests) passes with `QT_QPA_PLATFORM=offscreen`.
