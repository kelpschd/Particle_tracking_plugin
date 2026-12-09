# Roadmap / TODO

Planned work for napari-particle-tracker, roughly in priority order.

## Interoperability with the TrainTracks pipeline

- [ ] **Zarr import.** Open zarr movies (the layout TrainTracks writes: multi-channel `(T, C, Y, X)`) in the Import tab
      alongside ND2, TIFF, CZI, LIF and OIF, lazily so large movies do not have to fit in memory.
- [ ] **Zarr export.** Write the imported or preprocessed movie, and derived arrays such as detections or masks, to zarr.
- [ ] **GEFF-centered track saving.** Make the Graph Exchange File Format (`.geff`) the primary way to save and load
      tracks, instead of a flat CSV. GEFF holds the track graph (nodes with `t`, `y`, `x` and attributes; edges between
      linked detections), which lets splits, merges and gaps be represented properly. TrainTracks already writes
      `tracks.geff` / `tracks_clean.geff`, so tracks should round-trip between the two without conversion.
      Keep CSV export as a secondary format.
      - [ ] GEFF import into the validation queue.
      - [ ] GEFF export of kept tracks, with per-node provenance (manual / Kalman / edited) and the detection and tracking
            parameters stored in the file's metadata.
      - [ ] Stable track identifiers that survive a save/load round trip (TrainTracks uses a `track_uid` hash because
            integer ids are renumbered on import).

## Annotation workflow

- [x] Continuous "Add spot" mode: click repeatedly, auto-advance one frame per click (checkbox), Esc or the button to stop.
      Written 2026-12-07; not yet tested in the GUI.
- [x] Autosave of the validation state to `~/napari_particle_tracker_autosave/` (`_autosave.py`; debounced, atomic,
      old sessions kept). Written 2026-12-08; the non-GUI logic is tested (`tests/test_autosave.py`) and the user
      confirmed in napari on 2026-12-08 that it works.
- [ ] Warn when closing napari with tracks that have not been exported (autosave covers the data, not the habit).
- [ ] Per-point provenance column in exports (manual / Kalman / edited), not only the per-layer `track_source`.

## Project hygiene

- [ ] Add a `LICENSE` file (BSD-3-Clause is declared in `pyproject.toml`; the copyright holder is still to be decided).
- [ ] Tests for the non-GUI code (`_processing.py`, the Kalman linking and track filters).
- [ ] Replace `print()` calls with `logging`.
- [ ] Move the plugin into its own repository root, and move the example notebooks into `examples/` without hard-coded paths.
