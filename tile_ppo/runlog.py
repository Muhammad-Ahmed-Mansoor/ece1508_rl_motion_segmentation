"""Helpers for the training stages' output folders: config, checkpoints, RNG state, CSV logs and
progress lines. Checkpoints are saved every 20 minutes, so an interrupted stage can resume.
"""

import csv
import dataclasses
import json
import random
import time

import numpy as np
import torch

CKPT_PREFIX = "ckpt_"
CKPT_SUFFIX = ".pt"


def rng_state(generators):
    """Every RNG state: python, numpy, torch CPU and CUDA, and the named torch.Generators."""
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
             "generators": {}}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    for name, gen in generators.items():
        state["generators"][name] = gen.get_state()
    return state


def set_rng_state(state, generators):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    for name, gen in generators.items():
        gen.set_state(state["generators"][name].cpu())


def open_run(run_dir, cfg):
    """The config of a stage's folder. A new folder saves cfg to config.json; a folder that already
    has one is being resumed and keeps the saved config."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "config.json"
    if path.exists():
        return type(cfg)(**json.loads(path.read_text()))
    path.write_text(json.dumps(dataclasses.asdict(cfg), indent=1))
    return cfg


def checkpoint_paths(run_dir):
    return sorted(run_dir.glob(f"{CKPT_PREFIX}*{CKPT_SUFFIX}"))


def newest_checkpoint(run_dir):
    paths = checkpoint_paths(run_dir)
    if not paths:
        return None
    return paths[-1]


def save_atomic(obj, path):
    """Write to a temporary file first, so a crash never leaves a half-written checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class Checkpointer:
    """Saves ckpt_<step>.pt every `minutes` and deletes all but the last `keep`."""

    def __init__(self, run_dir, minutes, keep):
        self.run_dir = run_dir
        self.seconds = minutes * 60.0
        self.keep = keep
        self.last_save = time.time()

    def due(self):
        return time.time() - self.last_save >= self.seconds

    def save(self, obj, step):
        path = self.run_dir / f"{CKPT_PREFIX}{step:08d}{CKPT_SUFFIX}"
        save_atomic(obj, path)
        self.last_save = time.time()
        old = checkpoint_paths(self.run_dir)
        for p in old[:-self.keep]:
            p.unlink()
        return path


class CsvLog:
    """Appends rows to a CSV and flushes after every row. A resumed run appends to the existing file."""

    def __init__(self, path, fieldnames):
        self.fieldnames = list(fieldnames)
        new_file = not path.exists()
        if not new_file:
            with open(path, newline="") as f:
                header = next(csv.reader(f), None)
            if header:
                self.fieldnames = header
        self.file = open(path, "a", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames, extrasaction="ignore")
        if new_file:
            self.writer.writeheader()
            self.file.flush()

    def write(self, row):
        self.writer.writerow(row)
        self.file.flush()


def log_line(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)