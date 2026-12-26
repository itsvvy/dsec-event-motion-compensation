# Sensor Studio 50 ms global motion compensation

This directory transfers the repository's pure-DVS motion-compensation recipe
to a 320 x 320 Sensor Studio v3 master recording. CIS, slave events, and IMU
data are not used by the compensation.

## Outcome

The fixed 50 ms pipeline is:

1. apply the Sensor Studio preview-equivalent `mask_20hz` hot-pixel mask;
2. apply the preview 3 x 3 active-neighbor rule in 20 ms subwindows;
3. split each 50 ms window into signed temporal slices;
4. estimate one spatially global affine trajectory whose coefficients vary
   linearly and quadratically in time;
5. move events to the window midpoint and retain events that remain in the
   sensor field of view;
6. apply polarity-aware edge-normal residual compaction of at most 2 px.

The final residual stage keeps the exact event count, timestamps, and
polarities. It only moves events along the local normal toward a same-polarity
density ridge after the global motion has been removed.

| metric | 50 ms raw accumulation | global affine | optimized |
|---|---:|---:|---:|
| mean colored pixels | 33,371 | 30,234 | **24,657** |
| events per colored pixel | 0.713 | 0.779 | **0.969** |
| gradient energy per colored pixel | 0.338 | 0.408 | **0.409** |
| Laplacian energy per colored pixel | 6.391 | 7.961 | **8.240** |

The optimized video contains 186 frames at 20 fps over 9.30 seconds. The
residual stage preserves all 4,579,260 globally compensated events. Its mean
displacement is 1.21 px and its 95th percentile is 2.00 px.

## Directory layout

| path | contents |
|---|---|
| `data/session_2026-12-27_01-15-14/` | original master RAW, manifest, session log, and 20 Hz hot mask |
| `scripts/gmc_lab.py` | RAW-derived DAT loading, rendering, and shared helpers |
| `scripts/run_global_compensation.py` | filtering, global trajectory estimation, and HDF5 export |
| `scripts/residual_compaction.py` | bounded edge-normal residual compaction |
| `scripts/events_to_video_openeb.py` | DSEC-style OpenEB HDF5-to-MP4 renderer |
| `results/00_100ms_feasibility/` | historical 100 ms feasibility record |
| `results/10_20ms_vs_50ms/` | 20 ms versus 50 ms comparison record |
| `results/20_50ms_global_affine/` | 50 ms global-affine metrics and contact sheet |
| `results/30_50ms_optimized/` | optimized reports, metrics, images, and videos |

## Check videos

- [`results/30_50ms_optimized/master_filtered_50ms_gmc_compact.mp4`](results/30_50ms_optimized/master_filtered_50ms_gmc_compact.mp4):
  standalone optimized 50 ms event video.
- [`results/30_50ms_optimized/compare_current_vs_optimized_50ms.mp4`](results/30_50ms_optimized/compare_current_vs_optimized_50ms.mp4):
  previous global-affine result on the left and optimized result on the right.
- [`results/30_50ms_optimized/compare_raw_gmc_compact_50ms.mp4`](results/30_50ms_optimized/compare_raw_gmc_compact_50ms.mp4):
  raw accumulation, previous global affine, and optimized result.

All event videos use OFF events in red, ON events in blue, and an empty white
pixel, matching `events_to_video_openeb.py`.

## Reproduce

Dependencies are the repository's `requirements.txt` plus OpenEB/OpenCV and
FFmpeg. The checked-in RAW is EVT21 and is converted losslessly to an EventCD
DAT before Python processing:

```bash
metavision_file_to_dat \
  -i experiments/sensor_studio_50ms_gmc/data/session_2026-12-27_01-15-14/master.raw

python experiments/sensor_studio_50ms_gmc/scripts/run_global_compensation.py \
  --dat experiments/sensor_studio_50ms_gmc/data/session_2026-12-27_01-15-14/master_cd.dat \
  --hot-mask experiments/sensor_studio_50ms_gmc/data/session_2026-12-27_01-15-14/hot_pixel_masks/master_2629600159_dark_mask.npz \
  --output-dir work/sensor_studio_50ms_global \
  --window-ms 50 --preview-ms 20 \
  --search-radius 48 --coarse-step 6 --max-fev 1000

python experiments/sensor_studio_50ms_gmc/scripts/residual_compaction.py \
  --input-h5 work/sensor_studio_50ms_global/master_filtered_50ms_gmc.h5 \
  --output-dir work/sensor_studio_50ms_optimized \
  --window-ms 50 --max-displacement-px 2 \
  --density-sigma 3 --structure-sigma 9 --offset-step 0.25

python experiments/sensor_studio_50ms_gmc/scripts/events_to_video_openeb.py \
  work/sensor_studio_50ms_optimized/master_filtered_50ms_gmc_compact.h5 \
  work/sensor_studio_50ms_optimized/master_filtered_50ms_gmc_compact.mp4 \
  -dt_ms 50 --fps 20 --crf 18 --overwrite
```

Derived DAT files, HDF5 event streams, and work directories are intentionally
not committed. They are deterministic and can be regenerated from the raw
recording and scripts.

## Scope and limitations

- The global motion model has one spatial affine transform per frame with
  linear and quadratic time dependence.
- The residual compaction is required because rigid motion alone does not
  remove sensor threshold and random spatial spread around an edge.
- Compaction is capped at 2 px so it cannot replace large-motion estimation.
- The fastest motion windows still contain residual spread and do not exactly
  match an ideal static calibration-board event image.
- This remains an offline CPU experiment; it is not integrated into Sensor
  Studio recording or the RK3588 runtime.
