#!/usr/bin/env python3
"""Interactive I2-2000FPS optical-flow / motion-mask testbench.

Place this file in dataset_prep/inspection/ and run from the repository root:
    python dataset_prep/inspection/i2_optical_flow_testbench.py

Defaults (derived from this file's location; independent of working directory):
    dataset_prep/i2_scene_motion_manifest.csv
    data/original/i2_2000fps/i2-2kfps_v1/{train,test}/*.mp4
    data/inspection/flow_experiments/ (optional PNG exports)

Required: numpy, opencv-python (or opencv-contrib-python), Pillow, Tkinter.
Optional: torch and torchvision for pretrained RAFT Small / Large.

The original manifest and videos are READ-ONLY. No masks are saved unless you
explicitly click Export comparison PNG. Frame intervals are [start, start+64].

Interpreting results:
- Consecutive-pair optical flow F_t is a displacement in pixels at the chosen
  downscaled resolution, referenced to the FIRST image in the pair.
- Pair gap k estimates F_{t -> t+k}/k, in downscaled pixels per original frame.
- Aggregation is performed at fixed image coordinates, not along trajectories.
- Mean/max/percentile magnitude are *apparent motion*, including camera motion.
- The mask is a thresholded heuristic, NOT ground-truth segmentation.
"""

from __future__ import annotations

import argparse
import csv
import math
import queue
import re
import threading
import time
import tkinter as tk
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

CLIP_LENGTH = 65
# __file__ = <repo>/dataset_prep/inspection/i2_optical_flow_testbench.py
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "dataset_prep" / "i2_scene_motion_manifest.csv"
DEFAULT_VIDEO_ROOT = REPO_ROOT / "data" / "original" / "i2_2000fps" / "i2-2kfps_v1"
DEFAULT_EXPORT_DIR = REPO_ROOT / "data" / "inspection" / "flow_experiments"

RESOLUTIONS = (
    "128x64 (full)", "192x96 (full)", "256x128 (full)",
    "384x192 (full)", "512x256 (full)",
    "128x128 (center crop)", "256x256 (center crop)",
    "128x128 (stretch)", "256x256 (stretch)",
)
ESTIMATORS = (
    "OpenCV DIS (medium)", "OpenCV DIS (fast)", "OpenCV Farneback",
    "RAFT Small (pretrained)", "RAFT Large (pretrained)",
)
AGGREGATIONS = (
    "Mean magnitude", "Maximum magnitude", "90th percentile",
    "95th percentile", "75th percentile", "Median magnitude",
    "RMS magnitude", "Magnitude of mean vector",
)
PAIR_GAPS = (1, 2, 4, 8, 16)
SPEEDS = ("0.25x", "0.5x", "1x", "2x")
DARK = "#15181c"


@dataclass(frozen=True)
class Record:
    source_file: str
    alias: str
    motion_type: str
    num_frames: int

    @property
    def num_clips(self) -> int:
        return self.num_frames // CLIP_LENGTH


def load_manifest(path: Path) -> list[Record]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found:\n{path}")
    output = []
    seen = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        needed = {"source_file", "alias", "motion_type", "num_frames"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest requires columns: {sorted(needed)}")
        for i, row in enumerate(reader, start=2):
            source = row["source_file"].strip().replace("\\", "/")
            alias = row["alias"].strip()
            motion = row["motion_type"].strip()
            if not source or source in seen or not alias:
                raise ValueError(f"Missing/duplicate source or alias at CSV line {i}: {source}")
            if Path(source).is_absolute() or ".." in Path(source).parts:
                raise ValueError(f"Unsafe source_file path at line {i}: {source}")
            try:
                n = int(row["num_frames"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid num_frames at line {i}") from exc
            if n < CLIP_LENGTH:
                raise ValueError(f"Too few frames at line {i}: {source} ({n})")
            seen.add(source)
            output.append(Record(source, alias, motion, n))
    if not output:
        raise ValueError("Manifest is empty")
    return output


def parse_resolution(name: str) -> tuple[int, int, str]:
    match = re.match(r"(\d+)x(\d+) \((.*?)\)", name)
    if not match:
        raise ValueError(f"Bad resolution preset: {name}")
    return int(match.group(1)), int(match.group(2)), match.group(3)


def preprocess_gray_frames(frames: list[np.ndarray], preset: str) -> np.ndarray:
    """Return [65,H,W] uint8 grayscale at requested resolution.

    Full: preserve entire source field of view and 2:1 aspect ratio.
    Center crop: crop source to the desired target aspect before resizing.
    Stretch: preserve full field of view but distort aspect ratio.
    """
    width, height, mode = parse_resolution(preset)
    result = np.empty((len(frames), height, width), dtype=np.uint8)
    for i, bgr in enumerate(frames):
        h, w = bgr.shape[:2]
        if mode == "center crop":
            desired = width / height
            actual = w / h
            if actual > desired:
                crop_w = round(h * desired)
                left = (w - crop_w) // 2
                bgr = bgr[:, left:left + crop_w]
            elif actual < desired:
                crop_h = round(w / desired)
                top = (h - crop_h) // 2
                bgr = bgr[top:top + crop_h, :]
        # INTER_AREA is the appropriate default for this substantial downscale.
        small = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
        result[i] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return result


def decode_clip(path: Path, first_frame: int, length: int, cancel: threading.Event) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
        frames = []
        for i in range(length):
            if cancel.is_set():
                raise CancelledWork()
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(
                    f"Video ended during clip decode: {path.name}, "
                    f"requested frame {first_frame+i}. Check manifest num_frames.")
            frames.append(frame)
        return frames
    finally:
        cap.release()


class CancelledWork(Exception):
    pass


class FlowComputer:
    """Single-worker optical flow backend; caches pretrained models in RAM."""

    def __init__(self, device: str = "auto") -> None:
        self.device_option = device
        self.models: dict[str, tuple] = {}

    def estimate(self, grays: np.ndarray, estimator: str, gap: int,
                 cancel: threading.Event, progress) -> np.ndarray:
        count, height, width = grays.shape
        starts = list(range(count - gap))  # sliding pairs; 65-gap fields
        flows = np.empty((len(starts), height, width, 2), dtype=np.float32)
        if estimator.startswith("RAFT"):
            self._estimate_raft(grays, starts, gap, estimator, flows, cancel, progress)
        else:
            self._estimate_opencv(grays, starts, gap, estimator, flows, cancel, progress)
        return flows

    @staticmethod
    def _estimate_opencv(grays, starts, gap, estimator, flows, cancel, progress):
        if estimator.startswith("OpenCV DIS"):
            preset = (cv2.DISOPTICAL_FLOW_PRESET_MEDIUM if "medium" in estimator
                      else cv2.DISOPTICAL_FLOW_PRESET_FAST)
            if not hasattr(cv2, "DISOpticalFlow_create"):
                raise RuntimeError("OpenCV DIS is not available in this cv2 installation")
            dis = cv2.DISOpticalFlow_create(preset)
        else:
            dis = None
        for i, t in enumerate(starts):
            if cancel.is_set():
                raise CancelledWork()
            if dis is not None:
                uv = dis.calc(grays[t], grays[t + gap], None)
            else:
                uv = cv2.calcOpticalFlowFarneback(
                    grays[t], grays[t + gap], None,
                    pyr_scale=0.5, levels=4, winsize=15, iterations=4,
                    poly_n=7, poly_sigma=1.5, flags=0)
            flows[i] = uv / gap  # px per original 2000-fps frame
            if i % 4 == 3 or i == len(starts) - 1:
                progress(i + 1, len(starts))

    def _estimate_raft(self, grays, starts, gap, estimator, flows, cancel, progress):
        try:
            import torch
            from torchvision.models.optical_flow import (
                Raft_Large_Weights, Raft_Small_Weights, raft_large, raft_small)
        except Exception as exc:
            raise RuntimeError(
                "RAFT requires PyTorch and torchvision with working optical-flow "
                "models. Install compatible versions before selecting RAFT.\n"
                f"Details: {exc}") from exc

        if self.device_option == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.device_option
        _, height, width = grays.shape
        if height < 128 or width < 128:
            raise ValueError(
                f"TorchVision RAFT requires both dimensions >=128, got {width}x{height}. "
                "Choose 256x128 or larger, or square 128x128; "
                "DIS/Farneback support smaller resolutions.")
        key = f"{estimator}/{device}"
        if key not in self.models:
            if cancel.is_set():
                raise CancelledWork()
            if "Small" in estimator:
                weights = Raft_Small_Weights.DEFAULT
                model = raft_small(weights=weights, progress=True)
            else:
                weights = Raft_Large_Weights.DEFAULT
                model = raft_large(weights=weights, progress=True)
            model = model.eval().to(device)
            self.models[key] = model, weights, device
        model, weights, device = self.models[key]
        # RAFT expects H and W multiples of 8. Pad using replication, crop after.
        padded_h = math.ceil(height / 8) * 8
        padded_w = math.ceil(width / 8) * 8
        batch_size = 4 if device == "cuda" else 1
        for base in range(0, len(starts), batch_size):
            if cancel.is_set():
                raise CancelledWork()
            part = starts[base:base + batch_size]
            left = np.ascontiguousarray(grays[part])
            right = np.ascontiguousarray(grays[[t + gap for t in part]])
            a = torch.from_numpy(left).unsqueeze(1).repeat(1, 3, 1, 1)
            b = torch.from_numpy(right).unsqueeze(1).repeat(1, 3, 1, 1)
            a, b = weights.transforms()(a, b)
            if padded_h != height or padded_w != width:
                import torch.nn.functional as F
                a = F.pad(a, (0, padded_w-width, 0, padded_h-height), mode="replicate")
                b = F.pad(b, (0, padded_w-width, 0, padded_h-height), mode="replicate")
            with torch.inference_mode():
                prediction = model(a.to(device), b.to(device))[-1]
                result = prediction[:, :, :height, :width].permute(0, 2, 3, 1)
                result = result.float().cpu().numpy()
            flows[base:base+len(part)] = result / gap
            progress(base + len(part), len(starts))


def aggregate_flow(flows: np.ndarray, how: str) -> np.ndarray:
    """One scalar [H,W] map from [T,H,W,2] flow, in px/frame."""
    if how == "Magnitude of mean vector":
        return np.linalg.norm(np.mean(flows, axis=0), axis=-1).astype(np.float32)
    mag = np.hypot(flows[..., 0], flows[..., 1])
    if how == "Mean magnitude":
        out = np.mean(mag, axis=0)
    elif how == "Maximum magnitude":
        out = np.max(mag, axis=0)
    elif how == "RMS magnitude":
        out = np.sqrt(np.mean(mag * mag, axis=0))
    elif how == "Median magnitude":
        out = np.median(mag, axis=0)
    elif how in ("75th percentile", "90th percentile", "95th percentile"):
        q = int(how[:2])
        out = np.percentile(mag, q, axis=0)
    else:
        raise ValueError(f"Unknown aggregation: {how}")
    return out.astype(np.float32)


def heatmap_bgr(mag: np.ndarray) -> tuple[np.ndarray, float]:
    vmax = float(np.percentile(mag, 99))
    vmax = max(vmax, 1e-5)
    scaled = np.clip(mag * (255.0 / vmax), 0, 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), vmax


def mask_bgr(mag: np.ndarray, threshold: float, gray: np.ndarray,
             overlay: bool = False) -> tuple[np.ndarray, float]:
    mask = mag >= threshold
    fraction = float(mask.mean())
    if not overlay:
        return cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), fraction
    gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    tinted = gray3.copy()
    tinted[:, :, 2] = 255
    gray3[mask] = cv2.addWeighted(gray3, 0.38, tinted, 0.62, 0)[mask]
    return gray3, fraction


class Testbench(tk.Tk):
    def __init__(self, records: list[Record], video_root: Path,
                 manifest: Path, export_dir: Path, device: str = "auto") -> None:
        super().__init__()
        self.title("I2-2000FPS | Optical Flow and Motion Mask Testbench")
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1660, max(950, screen_w - 80))}x"
                      f"{min(950, max(650, screen_h - 85))}")
        self.minsize(min(1130, screen_w), min(720, screen_h))
        self.records = records
        self.video_root = video_root
        self.manifest = manifest
        self.export_dir = export_dir
        self.groups = defaultdict(list)
        for record in records:
            self.groups[record.alias].append(record)
        for recs in self.groups.values():
            recs.sort(key=lambda r: r.source_file)
        self.alias_names = sorted(self.groups, key=str.lower)
        self.alias_display = []
        self.video_display = []
        self.selected: Record | None = None
        self.clip_index = 0
        self.original_frames: list[np.ndarray] | None = None
        self.gray_frames: np.ndarray | None = None
        self.flows: np.ndarray | None = None
        self.scalar_maps: dict[str, np.ndarray] = {}
        self.mag_map: np.ndarray | None = None
        self.heat_bgr: np.ndarray | None = None
        self.mask_image: np.ndarray | None = None
        self.photos = {}
        self.current_frame = 0
        self.playing = False
        self.timer_id = None
        self.play_anchor = 0.0
        self.frame_anchor = 0
        self.dragging = False
        self._resize_timer = None
        self._current_compute_key = None

        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="i2-flow")
        self.jobs = queue.Queue()
        self.cancel = threading.Event()
        self.generation = 0
        self.computer = FlowComputer(device=device)
        # Small memory cache, makes toggling back to earlier estimator/gap faster.
        self.flow_cache: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.gray_cache: OrderedDict[tuple, np.ndarray] = OrderedDict()

        self.search_var = tk.StringVar()
        self.clip_var = tk.StringVar(value="1")
        self.res_var = tk.StringVar(value="256x128 (full)")
        self.method_var = tk.StringVar(value="OpenCV DIS (medium)")
        self.gap_var = tk.StringVar(value="1")
        self.agg_var = tk.StringVar(value="Mean magnitude")
        self.log_threshold_var = tk.DoubleVar(value=math.log10(0.05))
        self.threshold_entry_var = tk.StringVar(value="0.05")
        self.overlay_var = tk.BooleanVar(value=False)
        self.speed_var = tk.StringVar(value="0.5x")
        self.loop_var = tk.BooleanVar(value=True)
        self.seek_var = tk.IntVar(value=0)
        self.status_var = tk.StringVar(value="Ready")
        self.metric_var = tk.StringVar(value="Flow not computed")

        self._build()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.bind("<Configure>", self.on_resize)
        self.bind("<space>", self.on_space)
        self.bind("<Left>", lambda event: self.change_frame(-1) if self._safe_key(event) else None)
        self.bind("<Right>", lambda event: self.change_frame(+1) if self._safe_key(event) else None)
        self.after(70, self.poll_jobs)
        self.refresh_aliases()
        if self.alias_display:
            self.alias_list.selection_set(0)
            self.on_alias_selected()

    @staticmethod
    def _safe_key(event) -> bool:
        return not isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, ttk.Spinbox, tk.Listbox))

    def _build(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        header = ttk.Frame(self, padding=(12, 10, 12, 6))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Optical Flow / Motion Mask Testbench",
                  font=("Arial", 15, "bold")).pack(side="left")
        ttk.Label(header, text=f"    {len(self.records)} videos  |  "
                  f"{len(self.groups)} scene groups  |  "
                  f"{sum(r.num_clips for r in self.records):,} complete 65-frame clips"
                  ).pack(side="left")

        paned = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        paned.grid(row=1, column=0, sticky="nsew", padx=12, pady=3)
        main = ttk.Frame(paned)
        sidebar = ttk.Frame(paned, padding=(10, 0, 0, 0), width=290)
        paned.add(main, weight=5)
        paned.add(sidebar, weight=2)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)

        # Clip selector row, always above video previews.
        clipbar = ttk.Frame(main)
        clipbar.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        self.video_title = ttk.Label(clipbar, text="Select a video", font=("Arial", 10, "bold"))
        self.video_title.pack(side="left", padx=(0, 12))
        ttk.Button(clipbar, text="◀ Clip", command=lambda: self.change_clip(-1)).pack(side="left", padx=2)
        ttk.Label(clipbar, text="Clip #").pack(side="left", padx=(8, 3))
        self.clip_spin = ttk.Spinbox(clipbar, from_=1, to=1, width=6,
                                     textvariable=self.clip_var, command=self.load_selected_clip)
        self.clip_spin.pack(side="left")
        self.clip_spin.bind("<Return>", lambda event: self.load_selected_clip())
        self.clip_spin.bind("<FocusOut>", lambda event: self.load_selected_clip())
        ttk.Button(clipbar, text="Load", command=self.load_selected_clip).pack(side="left", padx=(5, 3))
        ttk.Button(clipbar, text="Next clip ▶", command=lambda: self.change_clip(1)).pack(side="left", padx=2)
        self.clip_info = ttk.Label(clipbar, text="")
        self.clip_info.pack(side="left", padx=(12, 0))

        # Two-by-two preview arrangement, video frames top, derived products bottom.
        previews = ttk.Frame(main)
        previews.grid(row=1, column=0, sticky="nsew")
        previews.columnconfigure((0, 1), weight=1, uniform="preview")
        previews.rowconfigure((0, 1), weight=1, uniform="preview")
        self.panels = {}
        for name, label, row, col in [
            ("original", "Original clip (colour, synchronized playback)", 0, 0),
            ("processed", "Downscaled clip (grayscale, same frame)", 0, 1),
            ("heat", "Aggregated optical-flow magnitude (px/frame)", 1, 0),
            ("mask", "Thresholded motion mask (whole 65-frame clip)", 1, 1),
        ]:
            tile = ttk.LabelFrame(previews, text=label, padding=3)
            tile.grid(row=row, column=col, sticky="nsew", padx=4, pady=3)
            tile.rowconfigure(0, weight=1)
            tile.columnconfigure(0, weight=1)
            img = tk.Label(tile, text="Select a clip", bg=DARK, fg="#cbd1d8", anchor="center")
            img.grid(row=0, column=0, sticky="nsew")
            footer = ttk.Label(tile, text="", font=("Arial", 9))
            footer.grid(row=1, column=0, sticky="ew", pady=(2, 0))
            self.panels[name] = (img, footer)

        bottom_player = ttk.Frame(main)
        bottom_player.grid(row=2, column=0, sticky="ew", pady=(5, 0))
        self.seek = tk.Scale(bottom_player, from_=0, to=CLIP_LENGTH-1, orient="horizontal",
                             showvalue=False, variable=self.seek_var, sliderlength=14)
        self.seek.pack(fill="x")
        self.seek.bind("<ButtonPress-1>", self.scrub_start)
        self.seek.bind("<ButtonRelease-1>", self.scrub_end)
        player = ttk.Frame(bottom_player)
        player.pack(fill="x")
        self.play_button = ttk.Button(player, text="Play", width=8, command=self.toggle_play)
        self.play_button.pack(side="left")
        ttk.Button(player, text="Restart", command=lambda: self.seek_frame(0)).pack(side="left", padx=4)
        ttk.Label(player, text="Playback:").pack(side="left", padx=(14, 4))
        sp = ttk.Combobox(player, textvariable=self.speed_var, values=SPEEDS,
                          width=7, state="readonly")
        sp.pack(side="left")
        sp.bind("<<ComboboxSelected>>", lambda event: self.reset_play_anchor())
        ttk.Checkbutton(player, text="Loop", variable=self.loop_var).pack(side="left", padx=9)
        self.frame_info = ttk.Label(player, text="", anchor="w")
        self.frame_info.pack(side="left", padx=10)

        # Right: searchable alias list followed by videos for selected alias.
        sidebar.rowconfigure(2, weight=1)
        sidebar.rowconfigure(5, weight=1)
        sidebar.columnconfigure(0, weight=1)
        ttk.Label(sidebar, text="Scene aliases", font=("Arial", 11, "bold")).grid(
            row=0, column=0, sticky="w")
        search = ttk.Entry(sidebar, textvariable=self.search_var)
        search.grid(row=1, column=0, sticky="ew", pady=(4, 5))
        self.search_var.trace_add("write", lambda *_: self.refresh_aliases())
        self.alias_list = self._scroll_list(sidebar, row=2)
        self.alias_list.bind("<<ListboxSelect>>", self.on_alias_selected)
        self.alias_count_label = ttk.Label(sidebar, text="")
        self.alias_count_label.grid(row=3, column=0, sticky="w", pady=(8, 3))
        ttk.Label(sidebar, text="Videos in selected alias",
                  font=("Arial", 11, "bold")).grid(row=4, column=0, sticky="w", pady=(4, 4))
        self.video_list = self._scroll_list(sidebar, row=5)
        self.video_list.bind("<<ListboxSelect>>", self.on_video_selected)
        self.video_meta = ttk.Label(sidebar, text="", justify="left", wraplength=300)
        self.video_meta.grid(row=6, column=0, sticky="ew", pady=(6, 2))

        # Settings row is *outside* preview area so it cannot disappear below.
        settings = ttk.LabelFrame(self, text="Optical flow and mask settings", padding=(10, 7))
        settings.grid(row=2, column=0, sticky="ew", padx=12, pady=(5, 3))
        line1 = ttk.Frame(settings)
        line1.pack(fill="x")
        ttk.Label(line1, text="Resolution").pack(side="left")
        self._choice(line1, self.res_var, RESOLUTIONS, 23,
                     self.on_processing_changed).pack(side="left", padx=(4, 14))
        ttk.Label(line1, text="Estimator").pack(side="left")
        self._choice(line1, self.method_var, ESTIMATORS, 25,
                     self.on_processing_changed).pack(side="left", padx=(4, 14))
        ttk.Label(line1, text="Pair gap").pack(side="left")
        self._choice(line1, self.gap_var, tuple(map(str, PAIR_GAPS)), 4,
                     self.on_processing_changed).pack(side="left", padx=(4, 14))
        ttk.Label(line1, text="Aggregation").pack(side="left")
        self._choice(line1, self.agg_var, AGGREGATIONS, 25,
                     self.on_aggregation_changed).pack(side="left", padx=(4, 4))

        line2 = ttk.Frame(settings)
        line2.pack(fill="x", pady=(8, 0))
        ttk.Label(line2, text="Motion threshold (px/frame)").pack(side="left")
        self.threshold_scale = ttk.Scale(line2, from_=-3.0, to=1.0,
                                         variable=self.log_threshold_var,
                                         command=self.on_threshold_slider)
        self.threshold_scale.pack(side="left", fill="x", expand=True, padx=(8, 6))
        threshold_entry = ttk.Entry(line2, width=9, textvariable=self.threshold_entry_var)
        threshold_entry.pack(side="left", padx=(0, 5))
        threshold_entry.bind("<Return>", self.on_threshold_entry)
        threshold_entry.bind("<FocusOut>", self.on_threshold_entry)
        ttk.Checkbutton(line2, text="Mask overlay", variable=self.overlay_var,
                        command=self.update_mask).pack(side="left", padx=(7, 12))
        ttk.Button(line2, text="Export comparison PNG", command=self.export_png).pack(side="left")

        footer = ttk.Frame(self, padding=(12, 5, 12, 7))
        footer.grid(row=3, column=0, sticky="ew")
        self.status_label = ttk.Label(footer, textvariable=self.status_var)
        self.status_label.pack(side="left")
        ttk.Label(footer, textvariable=self.metric_var).pack(side="right")

    @staticmethod
    def _scroll_list(parent, row):
        outer = ttk.Frame(parent)
        outer.grid(row=row, column=0, sticky="nsew")
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)
        lst = tk.Listbox(outer, exportselection=False, font=("DejaVu Sans Mono", 10),
                         selectmode=tk.SINGLE, activestyle="dotbox")
        lst.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(outer, orient="vertical", command=lst.yview)
        bar.grid(row=0, column=1, sticky="ns")
        lst.config(yscrollcommand=bar.set)
        return lst

    @staticmethod
    def _choice(parent, variable, values, width, callback):
        widget = ttk.Combobox(parent, textvariable=variable, values=values,
                              width=width, state="readonly")
        widget.bind("<<ComboboxSelected>>", callback)
        return widget

    def refresh_aliases(self):
        if not hasattr(self, "alias_list"):
            return
        old = None
        selection = self.alias_list.curselection()
        if selection and selection[0] < len(self.alias_display):
            old = self.alias_display[selection[0]]
        query = self.search_var.get().strip().lower()
        self.alias_display = [alias for alias in self.alias_names if query in alias.lower()]
        self.alias_list.delete(0, tk.END)
        for alias in self.alias_display:
            r = self.groups[alias]
            self.alias_list.insert(tk.END,
                                   f"{alias}  [{len(r)} vids, {sum(x.num_clips for x in r)} clips]")
        if old in self.alias_display:
            i = self.alias_display.index(old)
            self.alias_list.selection_set(i)
            self.alias_list.see(i)

    def on_alias_selected(self, _event=None):
        selected = self.alias_list.curselection()
        if not selected or selected[0] >= len(self.alias_display):
            return
        alias = self.alias_display[selected[0]]
        self.video_display = list(self.groups[alias])
        self.video_list.delete(0, tk.END)
        for rec in self.video_display:
            self.video_list.insert(tk.END,
                                   f"{rec.source_file}   [{rec.num_clips} clips | {rec.motion_type}]")
        self.alias_count_label.config(
            text=f"{len(self.video_display)} videos, "
                 f"{sum(r.num_clips for r in self.video_display)} clips")
        if self.video_display:
            # Retain selected video if filter/list refreshes; otherwise first video.
            idx = next((i for i, r in enumerate(self.video_display)
                        if self.selected is not None and r.source_file == self.selected.source_file), 0)
            self.video_list.selection_set(idx)
            self.video_list.see(idx)
            self.on_video_selected()

    def on_video_selected(self, _event=None):
        selection = self.video_list.curselection()
        if not selection or selection[0] >= len(self.video_display):
            return
        rec = self.video_display[selection[0]]
        if rec == self.selected:
            return
        self.selected = rec
        self.clip_index = 0
        self.clip_var.set("1")
        self.clip_spin.configure(to=rec.num_clips)
        self.video_title.configure(text=rec.source_file)
        self.video_meta.configure(
            text=f"Motion class: {rec.motion_type}\n"
                 f"Frames: {rec.num_frames:,}\n"
                 f"Complete clips: {rec.num_clips:,}\n"
                 f"Discarded tail: {rec.num_frames % CLIP_LENGTH} frames")
        self.load_clip()

    def change_clip(self, delta: int):
        if self.selected is None:
            return
        new = min(max(self.clip_index + delta, 0), self.selected.num_clips - 1)
        if new != self.clip_index:
            self.clip_index = new
            self.clip_var.set(str(new+1))
            self.load_clip()

    def load_selected_clip(self):
        if self.selected is None:
            return
        try:
            n = int(self.clip_var.get())
        except ValueError:
            self.clip_var.set(str(self.clip_index+1))
            return
        n = min(max(n, 1), self.selected.num_clips)
        self.clip_var.set(str(n))
        if self.clip_index != n-1:
            self.clip_index = n-1
            self.load_clip()

    def stop_current_job(self):
        self.cancel.set()
        self.cancel = threading.Event()
        self.generation += 1
        return self.generation, self.cancel

    def _clip_key(self):
        return (self.selected.source_file, self.clip_index)

    def _flow_key(self):
        return self._clip_key() + (self.res_var.get(), self.method_var.get(), int(self.gap_var.get()))

    def load_clip(self):
        if self.selected is None:
            return
        self.pause()
        self.original_frames = None
        self.gray_frames = None
        self.flows = None
        self.mag_map = None
        self.scalar_maps = {}
        self.heat_bgr = None
        self.mask_image = None
        self.current_frame = 0
        self.seek_var.set(0)
        self.clip_info.config(
            text=f"{self.clip_index+1}/{self.selected.num_clips}  |  "
                 f"frames {self.clip_index*CLIP_LENGTH:,}–"
                 f"{(self.clip_index+1)*CLIP_LENGTH-1:,}  |  "
                 f"{CLIP_LENGTH/2000*1000:.1f} ms capture")
        for panel in self.panels:
            self._clear_panel(panel, "Loading..." if panel == "original" else "Waiting...")
        self.metric_var.set("Flow not computed")
        self.start_compute(needs_decode=True)

    def on_processing_changed(self, _event=None):
        if self.selected is not None:
            # Recompute flow at a new resolution / estimator / pair gap.
            self.start_compute(needs_decode=self.original_frames is None)

    def start_compute(self, needs_decode: bool):
        if self.selected is None:
            return
        generation, cancel = self.stop_current_job()
        rec = self.selected
        clip = self.clip_index
        res = self.res_var.get()
        method = self.method_var.get()
        gap = int(self.gap_var.get())
        key = (rec.source_file, clip, res, method, gap)
        self._current_compute_key = key
        self.gray_frames = None
        self.flows = None
        self.mag_map = None
        self.scalar_maps = {}
        self.heat_bgr = None
        self.mask_image = None
        for name in ("processed", "heat", "mask"):
            self._clear_panel(name, "Computing...")
        self.metric_var.set("Flow not computed")
        if not needs_decode and key in self.flow_cache and self.original_frames is not None:
            gray, flow = self.flow_cache[key]
            self.flow_cache.move_to_end(key)
            self.gray_frames = gray
            self.flows = flow
            self.status_var.set("Cached flow loaded. Change aggregation or threshold freely.")
            self.refresh_aggregate()
            self.show_video_frame()
            return
        self.status_var.set("Loading video / computing flow...")
        prior_frames = self.original_frames if not needs_decode else None
        self.executor.submit(self.worker_compute, generation, cancel, rec, clip, res,
                             method, gap, prior_frames)

    def worker_compute(self, generation, cancel, rec, clip, res, method, gap, prior_frames):
        def emit(kind, *payload):
            self.jobs.put((kind, generation, payload))
        try:
            if prior_frames is not None:
                originals = prior_frames
            else:
                source_path = self.video_root / rec.source_file
                originals = decode_clip(source_path, clip * CLIP_LENGTH, CLIP_LENGTH, cancel)
                emit("decoded", originals)
            if cancel.is_set():
                raise CancelledWork()
            gray = preprocess_gray_frames(originals, res)
            emit("grays", gray)
            def report(done, total):
                emit("progress", done, total, method)
            if method.startswith("RAFT"):
                emit("notice", "Loading pretrained RAFT (first use may download weights) ...")
            flows = self.computer.estimate(gray, method, gap, cancel, report)
            if cancel.is_set():
                raise CancelledWork()
            emit("done", gray, flows, (rec.source_file, clip, res, method, gap))
        except CancelledWork:
            return
        except Exception as exc:
            emit("error", str(exc))

    def poll_jobs(self):
        try:
            while True:
                kind, generation, data = self.jobs.get_nowait()
                if generation != self.generation:
                    continue
                if kind == "decoded":
                    self.original_frames = data[0]
                    self.show_video_frame()
                    self.play()
                elif kind == "grays":
                    self.gray_frames = data[0]
                    self.show_video_frame()
                elif kind == "notice":
                    self.status_var.set(data[0])
                elif kind == "progress":
                    done, total, estimator = data
                    self.status_var.set(f"{estimator}: {done}/{total} frame pairs computed ...")
                elif kind == "done":
                    self.gray_frames, self.flows, key = data
                    self.flow_cache[key] = (self.gray_frames, self.flows)
                    self.flow_cache.move_to_end(key)
                    while len(self.flow_cache) > 2:
                        self.flow_cache.popitem(last=False)
                    self.refresh_aggregate()
                    self.status_var.set(
                        f"Ready: {len(self.flows)} flow fields from {CLIP_LENGTH} frames. "
                        "Adjust aggregation/threshold without rerunning flow.")
                elif kind == "error":
                    self.status_var.set(f"Error: {data[0]}")
                    messagebox.showerror("Flow computation failed", data[0])
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(70, self.poll_jobs)

    def on_aggregation_changed(self, _event=None):
        self.refresh_aggregate()

    def refresh_aggregate(self):
        if self.flows is None:
            return
        how = self.agg_var.get()
        if how not in self.scalar_maps:
            self.status_var.set(f"Aggregating {len(self.flows)} flow fields: {how} ...")
            self.update_idletasks()
            self.scalar_maps[how] = aggregate_flow(self.flows, how)
        self.mag_map = self.scalar_maps[how]
        self.heat_bgr, vmax = heatmap_bgr(self.mag_map)
        self.panels["heat"][1].config(
            text=f"Display scale: 0–{vmax:.4g} px/frame (99th percentile; saturated above)")
        self.update_mask()
        self.show_image("heat", self.heat_bgr)

    def on_threshold_slider(self, _value=None):
        threshold = 10.0 ** self.log_threshold_var.get()
        self.threshold_entry_var.set(f"{threshold:.4g}")
        self.update_mask()

    def on_threshold_entry(self, _event=None):
        try:
            threshold = float(self.threshold_entry_var.get().strip())
        except ValueError:
            return
        if not math.isfinite(threshold) or threshold <= 0:
            return
        self.log_threshold_var.set(math.log10(min(10, max(0.001, threshold))))
        self.update_mask()

    def update_mask(self):
        if self.mag_map is None or self.gray_frames is None:
            return
        try:
            threshold = float(self.threshold_entry_var.get())
            if threshold < 0 or not math.isfinite(threshold):
                return
        except ValueError:
            return
        result, area = mask_bgr(self.mag_map, threshold, self.gray_frames[self.current_frame],
                                self.overlay_var.get())
        self.mask_image = result
        self.show_image("mask", result)
        self.panels["mask"][1].config(
            text=f"Threshold ≥ {threshold:.4g} px/frame  |  {area*100:.1f}% selected")
        finite = self.mag_map[np.isfinite(self.mag_map)]
        mean_mag = float(np.mean(finite)) if finite.size else 0.0
        self.metric_var.set(f"Mean motion: {mean_mag:.4f} px/frame  |  Mask: {area*100:.1f}%")

    def _clear_panel(self, which, text):
        image, footer = self.panels[which]
        image.config(image="", text=text)
        self.photos.pop(which, None)
        footer.config(text="")

    def show_image(self, which, bgr: np.ndarray):
        label, _ = self.panels[which]
        h, w = bgr.shape[:2]
        available_w = max(200, label.winfo_width() - 12)
        available_h = max(110, label.winfo_height() - 12)
        scale = min(available_w/w, available_h/h, 2.5)
        tw, th = max(1, int(w*scale)), max(1, int(h*scale))
        if (tw, th) != (w, h):
            bgr = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.photos[which] = ImageTk.PhotoImage(Image.fromarray(rgb))
        label.config(image=self.photos[which], text="")

    def show_video_frame(self):
        if self.original_frames is not None:
            self.show_image("original", self.original_frames[self.current_frame])
            source_h, source_w = self.original_frames[0].shape[:2]
            self.panels["original"][1].config(
                text=f"{source_w}×{source_h} source (colour; MP4 playback typically 60 fps)")
        if self.gray_frames is not None:
            gray = self.gray_frames[self.current_frame]
            self.show_image("processed", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
            w, h, mode = parse_resolution(self.res_var.get())
            self.panels["processed"][1].config(text=f"{w}×{h} grayscale  |  {mode} field of view")
        if self.overlay_var.get() and self.mag_map is not None:
            self.update_mask()
        self.frame_info.config(text=f"Frame {self.current_frame+1}/{CLIP_LENGTH}  "
                                    "|  clip duration 32.5 ms at 2000 fps")
        if not self.dragging:
            self.seek_var.set(self.current_frame)

    def on_resize(self, event):
        if event.widget is not self:
            return
        if self._resize_timer:
            self.after_cancel(self._resize_timer)
        self._resize_timer = self.after(180, self.redraw_after_resize)

    def redraw_after_resize(self):
        self._resize_timer = None
        self.show_video_frame()
        if self.heat_bgr is not None:
            self.show_image("heat", self.heat_bgr)
        if self.mask_image is not None:
            self.show_image("mask", self.mask_image)

    def play(self):
        if self.original_frames is None or self.playing:
            return
        if self.current_frame >= CLIP_LENGTH - 1:
            self.current_frame = 0
        self.playing = True
        self.play_button.config(text="Pause")
        self.reset_play_anchor()
        self.schedule_tick()

    def pause(self):
        self.playing = False
        if self.timer_id is not None:
            self.after_cancel(self.timer_id)
            self.timer_id = None
        self.play_button.config(text="Play")

    def toggle_play(self):
        self.pause() if self.playing else self.play()

    def on_space(self, event):
        if self._safe_key(event):
            self.toggle_play()

    def reset_play_anchor(self):
        self.frame_anchor = self.current_frame
        self.play_anchor = time.monotonic()

    def schedule_tick(self):
        if self.playing:
            self.timer_id = self.after(33, self.tick)

    def tick(self):
        self.timer_id = None
        if not self.playing or self.original_frames is None:
            return
        speed = float(self.speed_var.get().removesuffix("x"))
        # File playback fps is 60, not original capture fps 2000.
        target = self.frame_anchor + int((time.monotonic()-self.play_anchor)*60.0*speed)
        if target >= CLIP_LENGTH:
            if self.loop_var.get():
                target %= CLIP_LENGTH
                self.current_frame = target
                self.reset_play_anchor()
            else:
                self.current_frame = CLIP_LENGTH - 1
                self.show_video_frame()
                self.pause()
                return
        if target != self.current_frame:
            self.current_frame = target
            self.show_video_frame()
        self.schedule_tick()

    def change_frame(self, offset):
        self.seek_frame(min(max(self.current_frame+offset, 0), CLIP_LENGTH-1))

    def seek_frame(self, frame):
        self.current_frame = min(max(int(frame), 0), CLIP_LENGTH-1)
        self.show_video_frame()
        self.reset_play_anchor()

    def scrub_start(self, _event):
        self.dragging = True

    def scrub_end(self, _event):
        self.dragging = False
        self.seek_frame(self.seek_var.get())

    def export_png(self):
        if self.original_frames is None or self.gray_frames is None or self.mag_map is None:
            messagebox.showinfo("Not ready", "Select a clip and compute optical flow first.")
            return
        output_dir = self.export_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        index = self.current_frame
        threshold = float(self.threshold_entry_var.get())
        gray = self.gray_frames[index]
        original = self.original_frames[index]
        hmap = self.heat_bgr
        mask, _ = mask_bgr(self.mag_map, threshold, gray, self.overlay_var.get())
        # Export each panel as a fixed 600x300 tile, preserving display geometry.
        texts = ["Source frame", "Downscaled grayscale", "Aggregate flow magnitude", "Thresholded motion mask"]
        images = [original, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), hmap, mask]
        canvas = Image.new("RGB", (1240, 752), (249, 249, 249))
        draw = ImageDraw.Draw(canvas)
        for i, (label, img) in enumerate(zip(texts, images)):
            x = 20 + (i % 2)*610
            y = 75 + (i // 2)*320
            draw.text((x, y-22), label, fill=(25, 25, 25))
            ih, iw = img.shape[:2]
            ratio = min(600 / iw, 280 / ih)
            dest = (round(iw*ratio), round(ih*ratio))
            rgb = cv2.cvtColor(cv2.resize(img, dest), cv2.COLOR_BGR2RGB)
            canvas.paste(Image.fromarray(rgb), (x + (600-dest[0])//2, y + (280-dest[1])//2))
        draw.text((20, 12), f"{self.selected.source_file}  |  {self.selected.alias}  |  clip {self.clip_index+1}  |  frame {index+1}/65", fill=(20, 20, 20))
        draw.text((20, 34), f"{self.res_var.get()}  |  {self.method_var.get()}  |  gap {self.gap_var.get()}  |  {self.agg_var.get()}  |  threshold {threshold:.4g} px/frame", fill=(20,20,20))
        draw.text((20, 721), "Source frame pair flow is estimated on downscaled grayscale frames. Motion includes camera-induced motion.", fill=(55,55,55))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"flow_{Path(self.selected.source_file).stem}_clip{self.clip_index+1:03d}_{timestamp}.png"
        output_path = output_dir / filename
        canvas.save(output_path)
        self.status_var.set(f"Exported comparison: {filename}")
        messagebox.showinfo("Comparison exported", f"Saved:\n{output_path}")

    def on_close(self):
        self.pause()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.destroy()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    p.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR,
                   help="Directory for optional comparison PNG exports (default: data/inspection/flow_experiments)")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                   help="RAFT compute device. OpenCV estimators always run on CPU.")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        records = load_manifest(args.manifest)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot load manifest: {exc}") from exc
    if not args.video_root.is_dir():
        raise SystemExit(f"Video root does not exist: {args.video_root}")
    app = Testbench(records, args.video_root.resolve(), args.manifest.resolve(),
                    args.export_dir.resolve(), args.device)
    app.mainloop()


if __name__ == "__main__":
    main()
