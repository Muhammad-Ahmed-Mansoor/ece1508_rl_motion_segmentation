# I2-2000FPS dataset preparation

This folder contains the manually curated scene/motion annotations, the fixed scene splits, and the code used to prepare I2-2000FPS for our motion-sensing experiments. The actual videos and processed clips are kept in `data/` and are not committed to Git.

## 1. Download the original dataset

The I2-2000FPS dataset is provided by the authors of [Quanta Video Restoration (QUIVER)](https://chennuriprateek.github.io/Quanta_Video_Restoration-QUIVER-/). The dataset download is also available [directly on Box](https://app.box.com/s/0yzzajq1pnhyya057ilerzjia4qtsvhc).

Download the archive and put it at:

```text
data/I2-2000fps_data.zip
```

Keep the ZIP filename as shown above, or change `ZIP_PATH` in `prepare_i2_2000fps.py`.

## 2. Prepare the clips

From the repository root, run:

```bash
python dataset_prep/prepare_i2_2000fps.py
```

The script reads `i2_scene_motion_manifest.csv` (our manual annotations) and `i2_scene_splits.csv` (fixed scene-disjoint split assignments). It extracts the required source videos from the ZIP and prepares the clips.

Current settings (editable near the top of `prepare_i2_2000fps.py`):

- Only videos labeled `foreground` are included: 109 videos across 17 scene groups.
- Each clip contains 65 consecutive frames (32.5 ms at the original 2,000 FPS). Clips do not overlap, and incomplete tails are discarded.
- Full field of view is resized to grayscale at **256×128**, or optionally **128×64**.
- Farneback optical flow is computed between consecutive frames (gap 1).
- Each clip has a mean flow-magnitude map and a mean signed flow-vector map.
- Low-motion clips are **not** filtered; motion-activity scores are recorded in the CSV indices.
- `NUM_WORKERS = 32` by default. Lower it on smaller machines. Existing valid clips can be reused when rerunning.

The split is fixed by scene, not by the original train/test folders. The current result is:

| Split | Scenes | Videos | 65-frame clips |
|---|---:|---:|---:|
| Train | 8 | 77 | 2,128 |
| Validation | 4 | 18 | 324 |
| Test | 5 | 14 | 315 |

## 3. Read the processed dataset

At the default resolution, the generated files are stored in:

```text
data/processed/i2_2000fps/256x128/
├── clips/             # One compressed NPZ per 65-frame clip
├── index.csv          # All clips and motion-activity scores
├── train.csv
├── val.csv
├── test.csv
├── scene_splits.csv
└── summary.json
```

Each NPZ contains:

| Array | Shape | Meaning |
|---|---|---|
| `frames` | `(65, 128, 256)` | Grayscale frames (`uint8`) |
| `motion_magnitude` | `(128, 256)` | Mean magnitude of consecutive-frame Farneback flow (`float32`) |
| `flow_uv` | `(128, 256, 2)` | Mean horizontal and vertical flow (`float32`) |

The flow labels describe **apparent image motion**, including motion caused by the camera, in pixels per original 2,000-FPS frame. The magnitude is the mean of the 64 vector *magnitudes*, not the magnitude of the mean vector. Direction can cancel in `flow_uv` if motion reverses.

To try the PyTorch `Dataset` and `DataLoader` example, run:

```bash
python dataset_prep/example_dataloader.py
```

In another Python script or a notebook started from the repository root:

```python
from torch.utils.data import DataLoader
from dataset_prep.i2_dataset import I2Dataset

train_data = I2Dataset(split="train", resolution="256x128")
train_loader = DataLoader(train_data, batch_size=4, shuffle=True, num_workers=2)

batch = next(iter(train_loader))
print(batch["frames"].shape)            # [4,65,1,128,256], float32 in [0,1]
print(batch["motion_magnitude"].shape)  # [4,1,128,256], px/frame
print(batch["flow_uv"].shape)           # [4,2,128,256], px/frame
```

Use `split="val"` or `split="test"` for evaluation. The loader preserves all motion-label values without thresholding or normalizing them. Use the CSV metadata (`alias`, `source_file`, `first_frame`) if you need to trace a prediction back to the original video.

## 4. Optional inspection tools

`inspection/` contains tools used while creating and checking the dataset:

- `i2_motion_reviewer.py`: replay source videos and inspect or adjust scene/motion annotations. It writes review drafts outside the committed manifest.
- `i2_optical_flow_testbench.py`: compare flow estimators, frame-pair gaps, resolutions, and motion maps on individual clips.
- `i2_processed_dataset_inspection.ipynb`: inspect processed clips, activity distributions, magnitude heatmaps, and mean flow vectors after preprocessing.

The manually reviewed manifest and split assignments in this directory are the authoritative inputs to the preparation script. Do not overwrite them with an inspection-tool draft without reviewing the changes.
