# I2-2000FPS inspection tools

These scripts support **manual review** of the I2-2000FPS video annotations and
visual investigation of optical-flow-based motion labels. They do **not**
automatically assign the final scene or motion categories.

## Layout

```
repo/
  dataset_prep/
    i2_scene_motion_manifest.csv       # Curated CSV, tracked in Git
    inspection/
      i2_motion_reviewer.py
      i2_optical_flow_testbench.py
  data/                                # Video files and review outputs, gitignored
    original/i2_2000fps/i2-2kfps_v1/
      train/*.mp4
      test/*.mp4
    inspection/
```

The tools resolve these paths from their own script locations, so they also
work when invoked while your shell is inside `dataset_prep/inspection`.

## Motion-category reviewer

```
python dataset_prep/inspection/i2_motion_reviewer.py
```

Review per-video scene aliases and motion categories (foreground, background,
mixed, static). The source manifest is **read-only**. Saves create/update:

- `data/inspection/i2_scene_motion_manifest_review_draft.csv`: entire table,
  including `num_frames` and other metadata; never silently overwrites Git.
- `data/inspection/i2_motion_reviewer_progress.csv`: records which videos were
  checked in this review pass; 'already annotated' does not imply 're-reviewed'.

If any edits are intended to become authoritative, compare the draft against
the committed CSV and promote it manually.

## Optical-flow testbench

```
python dataset_prep/inspection/i2_optical_flow_testbench.py
```

Select scene, video, and 65-frame clip; compare original and downsampled video,
optical-flow magnitude and thresholded masks. Choose estimator, frame-pair gap,
resolution, and aggregation. Comparison images export to the gitignored folder
`data/inspection/flow_experiments/` rather than the tracked source directory.

## Environment

Required: Python 3, `numpy`, `opencv-python` or `opencv-contrib-python`,
`Pillow`, and Tkinter. RAFT is optional and requires compatible PyTorch and
torchvision; DIS and Farneback run on CPU. A graphical desktop or remote X11/VNC
session is required.

**Provenance caveat:** The resulting categories were assigned manually, aided
by playback and optional optical-flow visualization. The saved labels reflect
video-level motion characteristics; they are not frame-level ground truth.
