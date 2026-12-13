"""Loads a whole split from disk once and keeps it on the GPU, so training never reads the disk again.
Clips are grouped by scene: metrics average within each scene first and then across scenes, and
training picks every scene equally often.
"""

import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import config
from config import H, T, W

LOAD_THREADS = 16


def read_split_csv(split):
    """Read data/processed/<split>.csv as a list of dicts, in file order."""
    with open(config.PROCESSED_DIR / f"{split}.csv", newline="") as f:
        return list(csv.DictReader(f))


def load_exclusions():
    """Ids of the training clips we leave out because their flow labels are broken."""
    with open(config.EXCLUSIONS_FILE, newline="") as f:
        return set(row["clip_id"] for row in csv.DictReader(f))


def load_clip(path):
    """Load one clip: frames uint8 (T, H, W) and labels (u, v, magnitude) in px/frame, (3, H, W)."""
    with np.load(path, allow_pickle=False) as clip:
        frames = clip["frames"]
        flow_uv = clip["flow_uv"].transpose(2, 0, 1)
        magnitude = clip["motion_magnitude"][None]
    labels = np.concatenate([flow_uv, magnitude], axis=0).astype(np.float32)
    if frames.shape != (T, H, W) or frames.dtype != np.uint8:
        raise ValueError(f"unexpected frames in {path}")
    return frames, labels


def evenly_spaced(n_total, n_keep):
    """Pick n_keep indices spread evenly over n_total."""
    picks = np.linspace(0, n_total - 1, n_keep).round().astype(int)
    return sorted(set(picks.tolist()))


class ClipSet:
    """One split held in memory. frames and labels sit on the GPU; rows is each clip's row in the
    split CSV, used to seed the evaluation codes; group_idx says which scene each clip belongs to. The
    test split is only loaded when allow_test is True."""

    def __init__(self, split, device, max_clips=0, allow_test=False):
        """Read the split CSV and load its clips in parallel threads, skipping the excluded ones."""
        if split == "test" and not allow_test:
            raise RuntimeError("the test split is only read with allow_test=True")
        table = read_split_csv(split)
        excluded = set()
        if split == "train":
            excluded = load_exclusions()
        keep = []
        for row_number, entry in enumerate(table):
            if entry["clip_id"] not in excluded:
                keep.append(row_number)
        if max_clips and max_clips < len(keep):
            subset = evenly_spaced(len(keep), max_clips)
            keep = [keep[i] for i in subset]

        paths = [config.PROCESSED_DIR / table[r]["file"] for r in keep]
        with ThreadPoolExecutor(LOAD_THREADS) as pool:
            clips = list(pool.map(load_clip, paths))

        n = len(keep)
        self.frames = torch.empty(n, T, H, W, dtype=torch.uint8, device=device)
        self.labels = torch.empty(n, 3, H, W, dtype=torch.float32, device=device)
        for i, (frames, labels) in enumerate(clips):
            self.frames[i] = torch.from_numpy(frames)
            self.labels[i] = torch.from_numpy(labels)

        self.device = device
        self.n_excluded = len(excluded)
        self.rows = keep
        self.clip_ids = [table[r]["clip_id"] for r in keep]
        aliases = [table[r]["alias"] for r in keep]
        self.groups = sorted(set(aliases))
        group_of_clip = [self.groups.index(a) for a in aliases]
        self.group_idx = torch.tensor(group_of_clip, device=device)

    def __len__(self):
        """Number of clips."""
        return self.frames.shape[0]


def scene_balanced_weights(group_idx):
    """Weight each clip by 1 / (clips in its scene), so every scene is equally likely."""
    counts = torch.bincount(group_idx)
    return 1.0 / counts[group_idx].float()


def sample_indices(weights, n, gen):
    """Draw n clip indices with replacement."""
    return torch.multinomial(weights, n, replacement=True, generator=gen)


def linear_lut(device):
    """Lookup table from a uint8 value to linear light (v / 255) ** 2.2."""
    values = torch.arange(256, device=device, dtype=torch.float64) / config.PIXEL_MAX
    return values.pow(config.GAMMA).float()


def linearize(frames_u8, lut):
    """Turn uint8 frames into linear light. The index is cast to int32 because a uint8 index would
    be treated as a boolean mask."""
    return lut[frames_u8.int()]