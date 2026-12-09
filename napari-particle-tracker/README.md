# napari-particle-tracker

A napari plugin for detecting and tracking puncta (for example tagged proteins or RNA granules) in live-cell
image series, and for reviewing, correcting and exporting the resulting tracks. It was developed for time-lapse
movies of neurons, but nothing in it is specific to neurons.

The plugin adds one dock widget, **Particle Tracker**, with five tabs that follow the workflow from raw movie
to exported tracks:

| Tab | What it does |
|---|---|
| Import | Opens a movie and puts each channel into the viewer as its own image layer. Reads ND2, TIFF, Zeiss CZI, Leica LIF and Olympus OIF/OIB files. It can also load previously saved spot or track CSVs for re-evaluation and movie export. |
| Detection | Optional background subtraction (a median filter of the temporal mean projection, subtracted from each frame), then Laplacian-of-Gaussian blob detection. A live preview lets you tune the threshold and sigma range before running the full movie. A density filter removes detections that pile up in the same small area across the movie. |
| Tracking | Links detections into tracks with a Kalman filter (maximum link distance, maximum missed frames), with optional filters on minimum track length, net displacement and self-intersections. |
| Validated Tracks | Shows the tracks you have kept. |
| Export | Writes validated tracks (or all tracks with a `kept` / `deleted` / `pending` status) to CSV together with the detection and tracking parameters, and writes per-track movies (MP4, GIF, AVI) and kymographs. |

Tracks produced by the Tracking tab go into a validation queue (**Open Tracks List**). For each track you can
show it in the viewer, keep it, delete it, or edit its spots, and you can add a new track by hand. Everything is
held in memory for the session, so export your work regularly.

## Installation

You need Python 3.10 or newer and a Qt backend for napari. In a fresh virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install "napari[all]"
pip install -e .
```

(`pip install -e ".[qt]"` installs napari with a Qt backend in the same step.)

If you edit `napari_particle_tracker/napari.yaml`, clear napari's plugin cache once:

```bash
python -m npe2 cache clear
```

## Running

Start napari and open the plugin from the menu (**Plugins > Particle Tracker**):

```bash
napari
```

or open the widget directly:

```bash
napari -w napari-particle-tracker
```

From a script or notebook:

```python
import napari

viewer = napari.Viewer()
viewer.window.add_plugin_dock_widget("napari-particle-tracker")
napari.run()
```

## Autosave

Every change to your tracks (keep, delete, edit, add a manual track, run tracking) is written a moment later to a
recovery CSV, so a closed or crashed napari window does not lose your work. The files are in
`~/napari_particle_tracker_autosave/` (set `NAPARI_PARTICLE_TRACKER_AUTOSAVE_DIR` to put them elsewhere), one
rolling file per image: `<image>__autosave.csv`. The first write of a new session moves the previous session's file
to `<image>__autosave.<date-time>.csv`, so old recovery files are never overwritten. The CSV has a `status` column
(`kept`, `deleted` or `pending`); to recover, keep the `kept` rows (and `pending` if you had not reviewed them).
Autosave is a safety net, not a replacement for the Export tab.

## Output format

Exported track CSVs contain one row per detection with the columns `particle` (track id), `frame` (0-based),
`y` and `x` (pixels), plus the parameters that produced them. Join tables on `particle` within one file only;
ids are not stable across files.

## Known limitations

- Linked positions are the Kalman filter's estimates, not the raw detector output.
- Validation state is autosaved for recovery (see above), but napari does not warn you on closing with tracks you
  have not exported.
- Automated tests cover only the non-GUI code (`pytest tests`).

## License

BSD-3-Clause, as declared in `pyproject.toml`. A `LICENSE` file has not been added yet.
