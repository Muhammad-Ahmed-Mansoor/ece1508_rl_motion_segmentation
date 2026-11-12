"""PyTorch Dataset for the processed I2-2000FPS clips.

The expensive frame decoding and optical flow were already done by
prepare_i2_2000fps.py. This class only reads the saved NPZ clips.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# The processed data lives in data/, not inside dataset_prep/.
REPO_ROOT = Path(__file__).resolve().parent.parent


class I2Dataset(Dataset):
    def __init__(self, split="train", resolution="256x128", data_dir=None):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be 'train', 'val', or 'test'")

        self.data_dir = (Path(data_dir) if data_dir is not None else
                         REPO_ROOT / "data" / "processed" / "i2_2000fps" / resolution)
        index_file = self.data_dir / f"{split}.csv"
        if not index_file.is_file():
            raise FileNotFoundError(
                f"Missing {index_file}\nRun dataset_prep/prepare_i2_2000fps.py first."
            )

        with index_file.open(newline="", encoding="utf-8-sig") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows:
            raise ValueError(f"No clips listed in {index_file}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.data_dir / row["file"]

        # Each NPZ is opened and closed here. This works with DataLoader workers.
        with np.load(path, allow_pickle=False) as clip:
            frames = clip["frames"]                 # [65,H,W], uint8
            magnitude = clip["motion_magnitude"]     # [H,W], px/frame
            flow = clip["flow_uv"]                   # [H,W,2], px/frame

        # [T,1,H,W], normalized grayscale for the sensing simulation/network.
        frames = torch.from_numpy(frames.astype(np.float32) / 255.0).unsqueeze(1)
        magnitude = torch.from_numpy(magnitude.astype(np.float32)).unsqueeze(0)
        flow = torch.from_numpy(np.ascontiguousarray(flow.transpose(2, 0, 1))).float()

        return {
            "frames": frames,
            "motion_magnitude": magnitude,
            "flow_uv": flow,
            "clip_id": row["clip_id"],
            "alias": row["alias"],
            "source_file": row["source_file"],
            "first_frame": int(row["first_frame"]),
            "p90_motion": float(row["p90_motion"]),
        }
