import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEFAULT_PKG = os.environ.get("CEP_PKG", str(Path(__file__).resolve().parents[2] / "cep_estimator"))
A1_CKPT = "runs/20261119-1404_a1_v2_dir/best.pt"


def use_package(pkg=None):
    """Make the estimator package (simulator, models, data) importable as `src`."""
    root = Path(pkg or DEFAULT_PKG).resolve()
    if not (root / "src" / "simulator.py").is_file():
        raise FileNotFoundError(f"estimator package not found at {root} (set --pkg or CEP_PKG)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def simulator(pkg=None):
    use_package(pkg)
    from src import simulator as sim
    return sim


class A1Estimator:
    """Streaming ConvGRU motion estimator. step(x_t) takes the sensor output
    (1, 4, H, W) and returns (u, v, magnitude) in px per frame, shape (3, H, W)."""

    def __init__(self, pkg=None, ckpt=A1_CKPT, device="cpu"):
        root = use_package(pkg)
        from src.compat import autocast
        from src.evaluate import load_model
        from src.models.common import raw_to_uvm
        self.model, cfg = load_model(str(root / ckpt), device)
        self.scale, self.head, self.tau = cfg["target_scale"], cfg["head"], cfg["tau"]
        self.device = device
        self._autocast, self._to_uvm = autocast, raw_to_uvm
        self.hidden = None

    def reset(self):
        self.hidden = None

    @torch.inference_mode()
    def step(self, x_t):
        with self._autocast(self.device):
            raw, self.hidden = self.model.step(x_t, self.hidden)
        return self._to_uvm(raw, self.head)[0] * self.scale


class V2Dataset:
    """Clips of the v2 dataset: frames uint8 (T, H, W), magnitude (H, W), flow_uv (2, H, W)."""

    def __init__(self, split="train", pkg=None, processed=None, exclusions=None):
        use_package(pkg)
        from src.config import DATASETS
        info = DATASETS["v2"]
        self.dir = Path(processed or info["processed"])
        exclusions = Path(exclusions or info["exclusions"])
        rows = pd.read_csv(self.dir / f"{split}.csv")
        if split == "train" and exclusions.is_file():
            excluded = set(pd.read_csv(exclusions)["clip_id"])
            rows = rows[~rows["clip_id"].isin(excluded)]
        self.files = list(rows["file"])
        self.clip_ids = list(rows["clip_id"])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with np.load(self.dir / self.files[i]) as z:
            return {"frames": z["frames"],
                    "magnitude": z["motion_magnitude"].astype(np.float32),
                    "flow_uv": z["flow_uv"].transpose(2, 0, 1).astype(np.float32)}
