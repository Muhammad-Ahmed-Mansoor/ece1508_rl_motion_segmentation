#!/usr/bin/env python3
"""Review scene aliases and motion categories for I2-2000FPS videos.

Place this file in dataset_prep/inspection/ and run from the repository root:
    python dataset_prep/inspection/i2_motion_reviewer.py

Reads the committed dataset_prep/i2_scene_motion_manifest.csv, including existing
aliases, motion categories, and frame counts. The committed manifest is READ-ONLY.
Edits are saved as a complete, four-column (or wider) review draft in
    data/inspection/i2_scene_motion_manifest_review_draft.csv
Review progress is tracked separately in
    data/inspection/i2_motion_reviewer_progress.csv

Promote the draft to the committed manifest manually after verifying changes.
Paths are resolved relative to this script, not the shell's working directory.
Required: OpenCV, Pillow, Tkinter.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import time
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk


# __file__ = <repo>/dataset_prep/inspection/i2_motion_reviewer.py
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "data" / "original" / "i2_2000fps" / "i2-2kfps_v1"
DEFAULT_MANIFEST = REPO_ROOT / "dataset_prep" / "i2_scene_motion_manifest.csv"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "inspection" / "i2_scene_motion_manifest_review_draft.csv"
DEFAULT_PROGRESS = REPO_ROOT / "data" / "inspection" / "i2_motion_reviewer_progress.csv"
MOTION_TYPES = ("foreground", "background", "mixed", "static")
MOTION_LABELS = {"foreground": "Foreground", "background": "Background (camera)",
                 "mixed": "Mixed", "static": "Static"}
PREVIEW_MAX = (1050, 600)
DISPLAY_FPS = 30  # Screen update limit; playback uses the MP4 frame rate.


def normalize_alias(text: str) -> str:
    return re.sub(r"\s+", "_", text.strip().lower())


def read_manifest(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Read the complete committed manifest without dropping metadata columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        required = {"source_file", "alias", "motion_type", "num_frames"}
        if not required.issubset(columns):
            raise ValueError(f"Manifest needs {sorted(required)}: {path}")
        records: dict[str, dict[str, str]] = {}
        for line_no, row in enumerate(reader, start=2):
            key = (row.get("source_file") or "").strip().replace("\\", "/")
            alias = (row.get("alias") or "").strip()
            motion = (row.get("motion_type") or "").strip().lower()
            if not key or key in records or not alias:
                raise ValueError(f"Invalid or duplicated source_file/alias at line {line_no}: {key}")
            if Path(key).is_absolute() or ".." in Path(key).parts:
                raise ValueError(f"Unsafe source_file at line {line_no}: {key}")
            if motion not in MOTION_TYPES:
                raise ValueError(f"Invalid motion_type at line {line_no}: {motion}")
            try:
                n = int(row["num_frames"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid num_frames at line {line_no}") from exc
            if n <= 0:
                raise ValueError(f"Invalid num_frames at line {line_no}: {n}")
            row = dict(row)
            row.update(source_file=key, alias=alias, motion_type=motion,
                       num_frames=str(n))
            records[key] = row
    if not records:
        raise ValueError(f"Manifest is empty: {path}")
    return records, columns


def read_review_draft(path: Path, initial: dict[str, dict[str, str]],
                      columns: list[str]) -> dict[str, dict[str, str]]:
    """Overlay only a verified, complete saved draft; keep the source manifest intact."""
    if not path.exists():
        return {key: row.copy() for key, row in initial.items()}
    draft, draft_columns = read_manifest(path)
    if set(draft) != set(initial):
        raise ValueError("Review draft video IDs differ from the committed manifest")
    if not set(columns).issubset(draft_columns):
        raise ValueError("Review draft does not preserve manifest metadata columns")
    for key in initial:
        if draft[key]["num_frames"] != initial[key]["num_frames"]:
            raise ValueError(f"Review draft changed num_frames for {key}")
        for column in columns:
            if column not in ("alias", "motion_type") and draft[key][column] != initial[key][column]:
                raise ValueError(f"Review draft changed protected column {column} for {key}")
    return draft


def read_review_progress(path: Path, known_ids: set[str]) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["source_file"]:
            raise ValueError(f"Invalid progress CSV header: {path}")
        reviewed = {row["source_file"].strip() for row in reader}
    if not reviewed.issubset(known_ids):
        raise ValueError("Progress file contains unknown source_file entries")
    return reviewed


def write_csv_atomic(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    temp.replace(path)


class MotionReviewer(tk.Tk):
    def __init__(self, root: Path, manifest_path: Path, output_path: Path,
                 progress_path: Path):
        super().__init__()
        self.title("I2-2000FPS | Curated scene + motion manifest review")
        self.geometry("1540x920")
        self.minsize(1100, 720)

        self.root_dir = root
        self.manifest_path = manifest_path
        self.output_path = output_path
        self.progress_path = progress_path
        base, self.csv_columns = read_manifest(manifest_path)
        self.rows = read_review_draft(output_path, base, self.csv_columns)
        self.aliases = {key: row["alias"] for key, row in self.rows.items()}
        self.motions = {key: row["motion_type"] for key, row in self.rows.items()}
        self.videos = [self.root_dir / key for key in sorted(self.aliases)]
        if not self.videos:
            messagebox.showerror("No videos", f"Manifest has no video rows: {manifest_path}")
            self.destroy()
            return
        missing = [p for p in self.videos if not p.is_file()]
        if missing:
            messagebox.showerror("Missing videos", f"{len(missing)} videos missing. First missing:\n{missing[0]}")
            self.destroy()
            return
        # Existing annotations are NOT the same as 'reviewed in this pass'.
        self.reviewed = read_review_progress(progress_path, set(self.rows))
        self.position = next((i for i, p in enumerate(self.videos)
                              if self.key(p) not in self.reviewed), 0)
        self.cap = None
        self.current_frame = None
        self.photo = None
        self.last_frame_idx = -1
        self.frame_count = 0
        self.source_fps = 60.0
        self.playing = False
        self.timer_id = None
        self.anchor_time = 0.0
        self.anchor_frame = 0
        self.dragging = False
        self.resume_after_scrub = False
        self._populating_aliases = False
        self._resize_job = None
        self._last_window_dimensions = None
        self.alias_list_values: list[str] = []
        self.speed_var = tk.StringVar(value="1x")
        self.loop_var = tk.BooleanVar(value=True)
        self.alias_var = tk.StringVar()
        self.motion_var = tk.StringVar(value="")
        self.search_var = tk.StringVar()
        self.seek_var = tk.IntVar(value=0)

        self._build_layout()
        self.bind("<Configure>", self.on_window_resize)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Control-s>", lambda _: self.save_current(advance=False))
        for number, value in enumerate(MOTION_TYPES, 1):
            self.bind(str(number), lambda event, v=value: self.select_motion_shortcut(event, v))
        self.bind("<space>", self.toggle_play_shortcut)
        self.load_video()

    def key(self, path: Path) -> str:
        return path.relative_to(self.root_dir).as_posix()

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        # Reserve a dedicated bottom row for navigation. The video image can
        # request a large height, but cannot push the navigation off-screen.
        self.rowconfigure(1, weight=1)

        top = ttk.Frame(self, padding=(12, 10, 12, 4))
        top.grid(row=0, column=0, sticky="ew")
        self.heading = ttk.Label(top, font=("Arial", 14, "bold"))
        self.heading.pack(anchor="w")
        self.stats = ttk.Label(top)
        self.stats.pack(anchor="w")

        main = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        main.grid(row=1, column=0, sticky="nsew", padx=12, pady=4)

        left = ttk.Frame(main, padding=(0, 0, 12, 0))
        right = ttk.Frame(main, padding=(12, 0, 0, 0))
        main.add(left, weight=4)
        main.add(right, weight=1)

        # Video display: frames are decoded on demand, never cached in bulk.
        self.video_label = tk.Label(left, bg="#101010", fg="white",
                                    text="Loading video...", anchor="center")
        self.video_label.pack(fill="both", expand=True)

        timeline = ttk.Frame(left)
        timeline.pack(fill="x", pady=(8, 2))
        self.seek = tk.Scale(timeline, from_=0, to=1, orient=tk.HORIZONTAL,
                             showvalue=False, variable=self.seek_var,
                             length=850, sliderlength=14)
        self.seek.pack(fill="x", expand=True)
        self.seek.bind("<ButtonPress-1>", self.on_scrub_start)
        self.seek.bind("<ButtonRelease-1>", self.on_scrub_end)
        self.frame_info = ttk.Label(left, text="")
        self.frame_info.pack(anchor="w")

        playback = ttk.Frame(left)
        playback.pack(fill="x", pady=(6, 9))
        self.play_btn = ttk.Button(playback, text="Pause", width=10,
                                   command=self.toggle_play)
        self.play_btn.pack(side="left", padx=(0, 6))
        ttk.Button(playback, text="Restart", command=lambda: self.seek_to(0)).pack(
            side="left", padx=(0, 12))
        ttk.Label(playback, text="Speed:").pack(side="left")
        speed_choice = ttk.Combobox(playback, width=6, state="readonly",
                                    textvariable=self.speed_var,
                                    values=("0.25x", "0.5x", "1x", "2x", "4x"))
        speed_choice.pack(side="left", padx=(5, 14))
        speed_choice.bind("<<ComboboxSelected>>", self.on_speed_changed)
        ttk.Checkbutton(playback, text="Loop", variable=self.loop_var).pack(side="left")
        ttk.Label(playback, text="(MP4 playback rate, not 2000-fps capture rate)").pack(
            side="left", padx=12)

        editor = ttk.LabelFrame(left, text="Scene group (review and correct if needed)", padding=10)
        editor.pack(fill="x", pady=(1, 7))
        self.saved_alias_label = ttk.Label(editor, text="Saved alias:")
        self.saved_alias_label.pack(anchor="w", pady=(0, 6))
        alias_line = ttk.Frame(editor)
        alias_line.pack(fill="x")
        ttk.Label(alias_line, text="Edit alias:").pack(side="left")
        self.alias_entry = ttk.Entry(alias_line, textvariable=self.alias_var,
                                     font=("Arial", 12))
        self.alias_entry.pack(side="left", fill="x", expand=True, padx=(10, 0))
        self.alias_entry.bind("<Return>", lambda _: self.save_current(advance=True))

        motion_box = ttk.LabelFrame(left, text="Motion category (one per video)", padding=10)
        motion_box.pack(fill="x", pady=(1, 7))
        radios = ttk.Frame(motion_box)
        radios.pack(fill="x")
        for number, key in enumerate(MOTION_TYPES, 1):
            ttk.Radiobutton(radios, text=f"{number}. {MOTION_LABELS[key]}",
                            variable=self.motion_var, value=key).pack(side="left", padx=(0, 20))
        self.saved_motion_label = ttk.Label(motion_box, text="Saved motion: [not annotated]")
        self.saved_motion_label.pack(anchor="w", pady=(7, 0))
        ttk.Label(motion_box,
                  text="Foreground: independent moving objects, steady camera.  "
                       "Background: global camera motion.  Mixed: both.  Static: negligible motion.",
                  wraplength=1020).pack(anchor="w", pady=(3, 0))

        # Navigation belongs to the root grid, not the video pane.  Its
        # dedicated row remains visible even when the decoded image is tall.
        nav = ttk.Frame(self, padding=(12, 5, 12, 5))
        nav.grid(row=2, column=0, sticky="ew")
        self.nav_buttons = {}
        for name, callback in [
            ("Previous", lambda: self.move(-1)),
            ("Save & Next", lambda: self.save_current(advance=True)),
            ("Save", lambda: self.save_current(advance=False)),
            ("Next (skip)", lambda: self.move(1)),
            ("Next unreviewed", self.next_unreviewed),
        ]:
            button = ttk.Button(nav, text=name, command=callback)
            button.pack(side="left", padx=(0, 7))
            self.nav_buttons[name] = button

        # Scrollable, searchable list of *all* saved aliases.
        ttk.Label(right, text="Existing aliases", font=("Arial", 12, "bold")).pack(
            anchor="w", pady=(0, 4))
        ttk.Label(right, text="Click an alias to copy it into Edit alias.").pack(
            anchor="w", pady=(0, 7))
        search = ttk.Entry(right, textvariable=self.search_var)
        search.pack(fill="x")
        self.search_var.trace_add("write", lambda *_: self.refresh_alias_list())
        ttk.Label(right, text="Filter aliases above; counts appear in brackets.").pack(
            anchor="w", pady=(4, 6))
        list_frame = ttk.Frame(right)
        list_frame.pack(fill="both", expand=True)
        self.alias_list = tk.Listbox(list_frame, exportselection=False,
                                      font=("DejaVu Sans Mono", 10),
                                      activestyle="underline", selectmode=tk.SINGLE)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.alias_list.yview)
        self.alias_list.configure(yscrollcommand=scrollbar.set)
        self.alias_list.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.alias_list.bind("<<ListboxSelect>>", self.choose_alias)

        side_buttons = ttk.Frame(right)
        side_buttons.pack(fill="x", pady=(8, 2))
        ttk.Button(side_buttons, text="Next video with same alias",
                   command=self.next_same_alias).pack(fill="x")

        self.status = ttk.Label(self, text="Shortcuts: 1-4 = motion class, Ctrl+S = save, Space = play/pause.  "
                                           "Next (skip) does not save. The committed manifest is read-only.",
                                padding=(12, 2, 12, 8))
        self.status.grid(row=3, column=0, sticky="ew")

    def update_stats(self) -> None:
        unique = len(set(v for v in self.aliases.values() if v))
        assigned = sum(bool(v) for v in self.aliases.values())
        counts = Counter(m for m in self.motions.values() if m)
        summary = "  ".join(f"{name.title()}: {counts[name]}" for name in MOTION_TYPES)
        self.stats.config(text=f"Aliases: {assigned}/{len(self.videos)}    "
                               f"Unique groups: {unique}    "
                               f"Reviewed this pass: {len(self.reviewed)}/{len(self.videos)}    |    {summary}")

    def refresh_alias_list(self) -> None:
        if not hasattr(self, "alias_list"):
            return
        counter = Counter(a for a in self.aliases.values() if a)
        query = self.search_var.get().strip().lower()
        self.alias_list_values = sorted(a for a in counter if query in a.lower())
        self._populating_aliases = True
        self.alias_list.delete(0, tk.END)
        for a in self.alias_list_values:
            self.alias_list.insert(tk.END, f"{a}  [{counter[a]}]")
        current = self.aliases.get(self.key(self.videos[self.position]), "")
        if current in self.alias_list_values:
            ix = self.alias_list_values.index(current)
            self.alias_list.selection_set(ix)
            self.alias_list.see(ix)
        self._populating_aliases = False

    def choose_alias(self, _event=None) -> None:
        if self._populating_aliases:
            return
        selected = self.alias_list.curselection()
        if selected:
            self.alias_var.set(self.alias_list_values[selected[0]])

    def load_video(self) -> None:
        self.pause()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        path = self.videos[self.position]
        key = self.key(path)
        self.heading.config(text=f"Video {self.position + 1}/{len(self.videos)}: {key}")
        self.update_stats()
        self.alias_var.set(self.aliases.get(key, ""))
        self.motion_var.set(self.motions.get(key, ""))
        saved_motion = MOTION_LABELS.get(self.motions.get(key, ""), "[not annotated]")
        self.saved_motion_label.config(text=f"Saved motion: {saved_motion}")
        self.saved_alias_label.config(
            text=f"Saved alias: {self.aliases.get(key, '[none]')}   "
                 f"| Reviewed: {'yes' if key in self.reviewed else 'no'}")
        self.refresh_alias_list()
        self.status.config(text="")

        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            self.video_label.config(text=f"Cannot open {key}", image="")
            self.cap.release()
            self.cap = None
            return
        self.frame_count = max(0, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.source_fps = fps if fps and 0 < fps < 1000 else 60.0
        self.last_frame_idx = -1
        self.seek.config(to=max(1, self.frame_count - 1))
        self.seek_var.set(0)
        ok, frame = self.cap.read()
        if not ok:
            self.video_label.config(text=f"Cannot decode {key}", image="")
            return
        self.show_frame(frame, 0)
        self.play()

    def on_window_resize(self, event) -> None:
        if event.widget is not self:
            return
        size = (event.width, event.height)
        if size == self._last_window_dimensions:
            return
        self._last_window_dimensions = size
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(80, self.redraw_current_frame)

    def redraw_current_frame(self) -> None:
        self._resize_job = None
        if self.current_frame is not None and self.last_frame_idx >= 0:
            self.show_frame(self.current_frame, self.last_frame_idx)

    def show_frame(self, bgr, index: int) -> None:
        self.current_frame = bgr
        self.last_frame_idx = index
        h, w = bgr.shape[:2]
        # Leave room for the timeline, alias editor, motion radios and bottom
        # navigation.  A full-resolution frame must not resize those widgets
        # out of view on a smaller desktop/VNC screen.
        if self.winfo_height() <= 1:
            self.update_idletasks()
        preview_height = min(PREVIEW_MAX[1], max(180, self.winfo_height() - 480))
        scale = min(PREVIEW_MAX[0] / w, preview_height / h, 1.5)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        if new_size != (w, h):
            bgr = cv2.resize(bgr, new_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.config(image=self.photo, text="")
        if not self.dragging:
            self.seek_var.set(index)
        duration = self.frame_count / self.source_fps if self.source_fps else 0
        self.frame_info.config(
            text=f"Frame {index + 1:,}/{self.frame_count:,}   "
                 f"| MP4 time: {index / self.source_fps:.2f} / {duration:.2f} s  "
                 f"| File FPS: {self.source_fps:g}")

    def play(self) -> None:
        if self.cap is None or self.playing:
            return
        if self.frame_count and self.last_frame_idx >= self.frame_count - 1:
            self.seek_to(0)
        self.playing = True
        self.play_btn.config(text="Pause")
        self.anchor_frame = self.last_frame_idx + 1
        self.anchor_time = time.monotonic()
        self.schedule_tick()

    def pause(self) -> None:
        self.playing = False
        if self.timer_id is not None:
            try:
                self.after_cancel(self.timer_id)
            except tk.TclError:
                pass
            self.timer_id = None
        if hasattr(self, "play_btn"):
            self.play_btn.config(text="Play")

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def speed(self) -> float:
        return {"0.25x": 0.25, "0.5x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}.get(
            self.speed_var.get(), 1.0)

    def on_speed_changed(self, _event=None) -> None:
        if self.playing:
            self.anchor_frame = self.last_frame_idx + 1
            self.anchor_time = time.monotonic()

    def schedule_tick(self) -> None:
        if self.playing:
            self.timer_id = self.after(round(1000 / DISPLAY_FPS), self.tick)

    def tick(self) -> None:
        self.timer_id = None
        if not self.playing or self.cap is None:
            return
        elapsed = time.monotonic() - self.anchor_time
        target = self.anchor_frame + int(elapsed * self.source_fps * self.speed())
        if target <= self.last_frame_idx:
            self.schedule_tick()
            return
        if self.frame_count and target >= self.frame_count:
            if self.loop_var.get():
                self.seek_to(0)
                self.play()
            else:
                self.pause()
            return
        skip = target - self.last_frame_idx - 1
        # For ordinary playback, skip a frame or two using grab().
        # If the decoder falls far behind, seek directly instead.
        if skip > 100:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        else:
            for _ in range(skip):
                if not self.cap.grab():
                    break
        ok, frame = self.cap.read()
        if not ok:
            if self.loop_var.get():
                self.seek_to(0)
                self.play()
            else:
                self.pause()
            return
        index = max(0, round(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        self.show_frame(frame, index)
        self.schedule_tick()

    def seek_to(self, index: int) -> None:
        if self.cap is None:
            return
        was_playing = self.playing
        self.pause()
        index = max(0, min(int(index), max(0, self.frame_count - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if ok:
            actual = max(0, round(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            self.show_frame(frame, actual)
        if was_playing:
            self.play()

    def on_scrub_start(self, _event=None) -> None:
        self.dragging = True
        self.resume_after_scrub = self.playing
        self.pause()

    def on_scrub_end(self, _event=None) -> None:
        self.dragging = False
        self.seek_to(self.seek_var.get())
        if self.resume_after_scrub:
            self.play()
        self.resume_after_scrub = False

    def select_motion_shortcut(self, event, motion: str) -> None:
        if isinstance(event.widget, (ttk.Entry, tk.Entry, ttk.Combobox, tk.Text)):
            return  # Don't intercept typing in alias/search fields.
        self.motion_var.set(motion)

    def toggle_play_shortcut(self, event) -> None:
        if isinstance(event.widget, (ttk.Entry, tk.Entry, ttk.Combobox, tk.Text)):
            return
        self.toggle_play()

    def is_unsaved(self) -> bool:
        key = self.key(self.videos[self.position])
        return (normalize_alias(self.alias_var.get()) != self.aliases.get(key, "")
                or self.motion_var.get() != self.motions.get(key, ""))

    def confirm_leave(self) -> bool:
        if self.is_unsaved():
            return messagebox.askyesno("Unsaved changes", "Discard unsaved alias or motion changes?")
        return True

    def move(self, delta: int) -> None:
        if not self.confirm_leave():
            return
        self.position = (self.position + delta) % len(self.videos)
        self.load_video()

    def save_current(self, advance: bool = False) -> None:
        alias = normalize_alias(self.alias_var.get())
        motion = self.motion_var.get()
        if not alias:
            self.status.config(text="Enter a scene alias before saving.")
            return
        if motion not in MOTION_TYPES:
            self.status.config(text="Select a motion category (1-4) before saving.")
            return

        key = self.key(self.videos[self.position])
        old_alias, old_motion = self.aliases[key], self.motions[key]
        aliases = dict(self.aliases)
        motions = dict(self.motions)
        aliases[key], motions[key] = alias, motion
        # Retain frame counts, source names, and any future metadata columns.
        new_rows = {k: row.copy() for k, row in self.rows.items()}
        new_rows[key]["alias"] = alias
        new_rows[key]["motion_type"] = motion
        rows = [[new_rows[k][col] for col in self.csv_columns]
                for k in self.rows]  # preserve original manifest order
        try:
            backup = self.output_path.with_suffix(self.output_path.suffix + ".bak")
            if self.output_path.is_file() and not backup.exists():
                shutil.copy2(self.output_path, backup)
            write_csv_atomic(self.output_path, self.csv_columns, rows)
            reviewed = self.reviewed | {key}
            write_csv_atomic(self.progress_path, ["source_file"],
                             [[k] for k in sorted(reviewed)])
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.rows = new_rows
        self.aliases, self.motions = aliases, motions
        self.reviewed.add(key)
        self.alias_var.set(alias)
        self.saved_alias_label.config(text=f"Saved alias: {alias}   | Reviewed: yes")
        self.saved_motion_label.config(text=f"Saved motion: {MOTION_LABELS[motion]}")
        self.update_stats()
        self.refresh_alias_list()
        changed = []
        if alias != old_alias:
            changed.append(f"alias {old_alias} → {alias}")
        if motion != old_motion:
            changed.append(f"motion {old_motion or '[none]'} → {motion}")
        self.status.config(text=f"Saved {key}" + ("  |  " + "; ".join(changed) if changed else ""))
        if advance:
            self.move(1)

    def next_unreviewed(self) -> None:
        if not self.confirm_leave():
            return
        for step in range(1, len(self.videos) + 1):
            i = (self.position + step) % len(self.videos)
            if self.key(self.videos[i]) not in self.reviewed:
                self.position = i
                self.load_video()
                return
        self.status.config(text="All videos have been reviewed!")

    def next_same_alias(self) -> None:
        if not self.confirm_leave():
            return
        value = self.aliases.get(self.key(self.videos[self.position]), "")
        if not value:
            return
        for step in range(1, len(self.videos)):
            i = (self.position + step) % len(self.videos)
            if self.aliases.get(self.key(self.videos[i])) == value:
                self.position = i
                self.load_video()
                return
        self.status.config(text=f"No other videos have alias '{value}'.")

    def close(self) -> None:
        if not self.confirm_leave():
            return
        self.pause()
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
            self._resize_job = None
        if self.cap is not None:
            self.cap.release()
        self.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-root", "--root", dest="root", type=Path,
                        default=DEFAULT_ROOT,
                        help="Directory containing train/ and test/ MP4 files")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="Curated manifest (read-only)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Review draft with all manifest columns; source is never overwritten")
    parser.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS,
                        help="CSV recording which videos were reviewed in this pass")
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error(f"Missing manifest: {args.manifest}")
    if not args.root.is_dir():
        parser.error(f"Missing video root: {args.root}")
    if args.output.resolve() == args.manifest.resolve():
        parser.error("--output must differ from --manifest to protect the curated CSV")
    if args.progress.resolve() in (args.output.resolve(), args.manifest.resolve()):
        parser.error("--progress must be a separate CSV")
    app = MotionReviewer(args.root.resolve(), args.manifest.resolve(),
                         args.output.resolve(), args.progress.resolve())
    app.mainloop()


if __name__ == "__main__":
    main()
