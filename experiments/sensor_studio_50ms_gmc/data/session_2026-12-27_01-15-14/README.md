# Recording provenance

This is the master-camera subset required by the 50 ms experiment.

- Source session: `/media/astri/SD-FAT32/2026-12-27_01-15-14`
- Recording command:
  `./start_sensor_studio_v3_trailtest.sh --dvs-trail-threshold-us 20000`
- Camera role: DVS master, serial `2629600159`
- Geometry: 320 x 320
- Encoding: EVT21
- Master events: 7,793,740 over 9.29 s

Included files:

- `master.raw`: original master-camera recording, unchanged;
- `manifest.json`: Sensor Studio session manifest;
- `logs/session.log`: original session log;
- `hot_pixel_masks/master_2629600159_dark_mask.npz`: `mask_20hz` used by the
  Sensor Studio preview and this offline playback path.

The CIS video, slave event stream, and IMU arrays are omitted because this
experiment is master-only and deliberately pure DVS. They remain available in
the original SD-card session.

SHA-256:

```text
a3e1ea195acfd7560322b74b78c0333469ba733a3607b3d5d784d8cd23577804  master.raw
905dad47e81fede046010513117b3501288f8e5e65f79c497fd81572b6813bcf  hot_pixel_masks/master_2629600159_dark_mask.npz
```
