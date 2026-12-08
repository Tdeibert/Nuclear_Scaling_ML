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
| R | Restore to unreviewed |
| N / P | Next / previous |

Keys are scoped to napari's viewer; typing in reviewer/note fields is ordinary text entry. Decisions do not automatically advance. Restore appends a new event and clears the active reason/note; prior events remain available in Show review history. Changing a reason/note requires pressing a decision button to save. Excluded detections remain visible in red. Use `curation_state == 'valid'` for a conservative analysis subset; unreviewed and uncertain remain separate.

## Connect your pipeline

Export your dataframe to CSV (for example `df.to_csv('detections.csv', index=False)`) and create `project.json`. See `sample-project.json` and `schema.md`. Relative paths resolve beside the configuration. The app uses a **separate curation database**, never modifies your pipeline SQLite database, and accepts additional CSV columns as provenance. SQL extraction should be done upstream with your pipeline's own table/query conventions.

Each FOV points to one scalar TIFF or NPY stack, with declared axes `YX`, `ZYX`, `TYX`, or `TZYX`. Channels must be selected upstream. Masks are optional integer instance-label stacks of identical shape and axes. `label_id` maps a detection to a mask instance; it is not assumed to equal `nucleus_id`. TIFF loading is eager; NPY uses memory mapping. The image cache holds two source arrays. Large tiled pyramids, OME-Zarr, multichannel selection, and asynchronous IO are future extensions.

`time_min` is the physical plot coordinate. `frame_index` is a distinct integer array index. `best_z`, frame, and centroid coordinates are zero-based; x/y are pixels in the original uncropped image. `area_um2` is already calibrated upstream. No hidden coordinate conversion or inferred frame mapping occurs. Validate checks columns, identities, finite numeric values, image dimensions, mask type, and bounds before launch.

Use a new dataset ID/database when changing detection measurements, model version, source paths, or source-axis configuration. Existing imported rows and source/model metadata are checked on reopen. Source files should themselves be immutable/versioned; the MVP hashes them at export, not at every launch, so replacing image bytes in place before export is not detected against the original import.

## Training exports

Use Export training snapshot or:

```bash
nuclear-curator export demo-project/project.json training-snapshot-001
```

Destination must not already exist. Valid and invalid examples export as individual folders named by stable detection ID. Each contains:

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
