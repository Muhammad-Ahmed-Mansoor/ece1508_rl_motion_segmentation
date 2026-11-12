#!/usr/bin/env python3
"""Prepare I2-2000FPS clips and optical-flow labels from the original ZIP.

Put this script in dataset_prep/ and run it from anywhere:
    python dataset_prep/prepare_i2_2000fps.py

The videos and processed clips stay in data/, which should be gitignored.
The manually reviewed manifest and fixed scene split CSV stay in
dataset_prep/ and are never changed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ----------------------------- Settings ---------------------------------
# Width and height in pixels. Changing this makes a separate output folder.
IMAGE_SIZE = (256, 128)             # Can also use (128, 64)
CLIP_LENGTH = 65                    # 65 frames at 2000 fps = 32.5 ms
NUM_WORKERS = 32                   # Reduce on computers with fewer CPU cores/RAM
# Used for reporting only. The actual split is read from i2_scene_splits.csv.
TARGET_SPLIT_RATIOS = (0.70, 0.15, 0.15)
INCLUDED_MOTION_TYPES = ("foreground",)
OVERWRITE_CLIPS = False            # False = resume without recomputing saved clips

# Farneback settings match the optical-flow inspection testbench (gap = 1).
FLOW_PYR_SCALE = 0.5
FLOW_LEVELS = 4
FLOW_WINSIZE = 15
FLOW_ITERATIONS = 4
FLOW_POLY_N = 7
FLOW_POLY_SIGMA = 1.5

# Paths are relative to the repository, not the terminal's current directory.
REPO = Path(__file__).resolve().parent.parent
ZIP_PATH = REPO / "data/I2-2000fps_data.zip"
MANIFEST_PATH = REPO / "dataset_prep/i2_scene_motion_manifest.csv"
SCENE_SPLITS_PATH = REPO / "dataset_prep/i2_scene_splits.csv"
VIDEO_DIR = REPO / "data/original/i2_2000fps/i2-2kfps_v1"
OUTPUT_DIR = REPO / "data/processed/i2_2000fps" / f"{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}"
# ------------------------------------------------------------------------


SPLITS = ("train", "val", "test")
VIDEO_PATTERN = re.compile(r"^(train|test)/(train|test)_\d+\.mp4$")


def read_manifest(path):
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"source_file", "alias", "motion_type", "num_frames"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain: {', '.join(sorted(required))}")
        records = []
        seen = set()
        for line_no, row in enumerate(reader, 2):
            name = row["source_file"].strip().replace("\\", "/")
            alias = row["alias"].strip()
            motion = row["motion_type"].strip().lower()
            if not VIDEO_PATTERN.fullmatch(name) or name.split("/")[0] != name.split("/")[1].split("_")[0]:
                raise ValueError(f"Unexpected source filename on line {line_no}: {name}")
            if name in seen or not alias or not motion:
                raise ValueError(f"Duplicate filename or missing label on line {line_no}: {name}")
            seen.add(name)
            try:
                frames = int(row["num_frames"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid frame count on line {line_no}: {name}") from exc
            if frames < 1:
                raise ValueError(f"Nonpositive frame count on line {line_no}: {name}")
            records.append({"source_file": name, "alias": alias,
                            "motion_type": motion, "num_frames": frames,
                            "num_clips": frames // CLIP_LENGTH})
    if not records:
        raise ValueError("Manifest is empty")
    return records


def archive_members(archive, expected_names):
    """Match original ZIP paths to manifest paths, ignoring ZIP wrapper folders."""
    matches = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/").lstrip("/")
        parts = name.split("/")
        if len(parts) < 2:
            continue
        source = "/".join(parts[-2:])
        if source not in expected_names:
            continue
        if source in matches:
            raise ValueError(f"ZIP has multiple files matching {source}")
        matches[source] = info
    missing = expected_names - set(matches)
    if missing:
        raise ValueError(f"ZIP is missing {len(missing)} manifest videos. Example: {sorted(missing)[0]}")
    return matches


def extract_selected_videos(records, all_records):
    """Only extract videos we'll actually use. Keep them for resuming later."""
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Archive not found: {ZIP_PATH}")
    wanted = {record["source_file"] for record in records}
    with zipfile.ZipFile(ZIP_PATH) as archive:
        # Check archive membership against ALL 280 manifest entries, not just foreground.
        all_members = archive_members(archive, {r["source_file"] for r in all_records})
        for source in tqdm(sorted(wanted), desc="Extracting MP4s", unit="video"):
            info = all_members[source]
            target = VIDEO_DIR / source
            if target.is_file() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".mp4.part")
            try:
                with archive.open(info) as inp, temp.open("wb") as out:
                    shutil.copyfileobj(inp, out, length=1024 * 1024)
                if temp.stat().st_size != info.file_size:
                    raise IOError(f"Incomplete extraction: {source}")
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)


def choose_scene_splits(records):
    """Read the fixed, reviewed scene split instead of choosing one randomly.

    All videos with the same alias get the same split. This also makes it
    easy to use the exact same train/val/test scenes for both resolutions.
    """
    if not SCENE_SPLITS_PATH.is_file():
        raise FileNotFoundError(f"Missing scene split CSV: {SCENE_SPLITS_PATH}")

    chosen = {}
    with SCENE_SPLITS_PATH.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"alias", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Scene split CSV needs alias and split columns")
        for row in reader:
            alias = row["alias"].strip()
            split = row["split"].strip().lower()
            if alias in chosen:
                raise ValueError(f"Duplicate scene in split CSV: {alias}")
            if not alias or split not in SPLITS:
                raise ValueError(f"Invalid scene/split: {alias!r}, {split!r}")
            chosen[alias] = split

    expected = {row["alias"] for row in records}
    if set(chosen) != expected:
        missing = sorted(expected - set(chosen))
        extra = sorted(set(chosen) - expected)
        raise ValueError(f"Scene split does not match selected manifest scenes. "
                         f"Missing: {missing}; extra: {extra}")

    for a, b in (("roadside", "roadside_closeup"),
                 ("basketball", "basketball_dribble"),
                 ("blue_flower_bee", "white_flower_bee"),
                 ("004_blue_car", "red_car_turning")):
        # We kept these potentially overlapping environments together.
        if a in chosen and b in chosen and chosen[a] != chosen[b]:
            raise ValueError(f"Related scenes should share a split: {a}, {b}")

    if set(chosen.values()) != set(SPLITS):
        raise ValueError("Train, val and test all need at least one scene")
    return chosen


def clip_id(source_file, index):
    parent, filename = source_file.split("/")
    return f"{parent}_{Path(filename).stem}_clip{index:04d}"


def make_clip_row(record, index, split, scores):
    cid = clip_id(record["source_file"], index)
    return {
        "clip_id": cid,
        "file": f"clips/{cid}.npz",            # Relative to OUTPUT_DIR
        "source_file": record["source_file"],
        "alias": record["alias"],
        "motion_type": record["motion_type"],
        "split": split,
        "clip_index": index,
        "first_frame": index * CLIP_LENGTH,
        "last_frame": (index + 1) * CLIP_LENGTH - 1,
        **scores,
    }


def motion_scores(magnitude):
    # These are descriptive statistics, not thresholds for deleting clips.
    return {
        "mean_motion": round(float(np.mean(magnitude)), 8),
        "p90_motion": round(float(np.percentile(magnitude, 90)), 8),
        "p99_motion": round(float(np.percentile(magnitude, 99)), 8),
    }


def valid_cached_clip(path):
    """Read saved labels so a resumed run can rebuild the CSV index."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if (z["frames"].shape != (CLIP_LENGTH, IMAGE_SIZE[1], IMAGE_SIZE[0])
                    or z["motion_magnitude"].shape != (IMAGE_SIZE[1], IMAGE_SIZE[0])
                    or z["flow_uv"].shape != (IMAGE_SIZE[1], IMAGE_SIZE[0], 2)
                    or z["frames"].dtype != np.uint8):
                return None
            magnitude = z["motion_magnitude"]
            if not np.isfinite(magnitude).all():
                return None
            return motion_scores(magnitude)
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
        return None


def make_labels(frames):
    """Mean flow at fixed image coordinates (not object tracking).

    Mean |flow| captures motion activity even if direction reverses.
    Mean (u,v) keeps directional information, but opposite motions may cancel.
    """
    height, width = frames.shape[1:]
    summed_magnitude = np.zeros((height, width), np.float32)
    summed_uv = np.zeros((height, width, 2), np.float32)
    for i in range(CLIP_LENGTH - 1):
        flow = cv2.calcOpticalFlowFarneback(
            frames[i], frames[i + 1], None,
            pyr_scale=FLOW_PYR_SCALE, levels=FLOW_LEVELS,
            winsize=FLOW_WINSIZE, iterations=FLOW_ITERATIONS,
            poly_n=FLOW_POLY_N, poly_sigma=FLOW_POLY_SIGMA, flags=0)
        summed_uv += flow
        summed_magnitude += np.hypot(flow[..., 0], flow[..., 1])
    return summed_magnitude / (CLIP_LENGTH - 1), summed_uv / (CLIP_LENGTH - 1)


def save_clip(path, frames, magnitude, uv):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".npz.part")
    try:
        with temp.open("wb") as out:
            np.savez_compressed(out, frames=frames,
                                motion_magnitude=magnitude, flow_uv=uv)
        os.replace(temp, path)  # Interrupted writes cannot look like finished clips.
    finally:
        temp.unlink(missing_ok=True)


def process_video(record, split):
    """Each worker processes one source video, keeping only one clip in RAM."""
    cv2.setNumThreads(1)  # Avoid 32 workers each spawning more OpenCV threads.
    video_path = VIDEO_DIR / record["source_file"]
    rows = []
    count = record["num_clips"]
    cache_paths = [OUTPUT_DIR / "clips" / (clip_id(record["source_file"], i) + ".npz")
                   for i in range(count)]
    cached = ([None] * count if OVERWRITE_CLIPS else
              [valid_cached_clip(path) for path in cache_paths])
    if all(scores is not None for scores in cached):
        return [make_clip_row(record, i, split, cached[i]) for i in range(count)]

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    try:
        for i, path in enumerate(cache_paths):
            if cached[i] is not None:
                rows.append(make_clip_row(record, i, split, cached[i]))
                continue
            first = i * CLIP_LENGTH
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
            frames = np.empty((CLIP_LENGTH, IMAGE_SIZE[1], IMAGE_SIZE[0]), np.uint8)
            for j in range(CLIP_LENGTH):
                ok, bgr = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode frame {first+j} in {video_path}")
                # Same order used in the inspection testbench: resize, then gray.
                small = cv2.resize(bgr, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
                frames[j] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            magnitude, uv = make_labels(frames)
            if not np.isfinite(magnitude).all() or not np.isfinite(uv).all():
                raise RuntimeError(f"Nonfinite optical flow in {video_path}, clip {i}")
            save_clip(path, frames, magnitude, uv)
            rows.append(make_clip_row(record, i, split, motion_scores(magnitude)))
    finally:
        capture.release()
    return rows


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    try:
        with temp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    if IMAGE_SIZE not in ((256, 128), (128, 64)):
        raise ValueError("IMAGE_SIZE must be (256, 128) or (128, 64)")
    if CLIP_LENGTH < 2 or NUM_WORKERS < 1:
        raise ValueError("CLIP_LENGTH >= 2 and NUM_WORKERS >= 1 are required")
    if len(TARGET_SPLIT_RATIOS) != 3 or not np.isclose(sum(TARGET_SPLIT_RATIOS), 1.0):
        raise ValueError("TARGET_SPLIT_RATIOS must contain three ratios summing to 1")

    all_records = read_manifest(MANIFEST_PATH)
    selected = [r for r in all_records if r["motion_type"] in INCLUDED_MOTION_TYPES]
    if not selected:
        raise ValueError("No videos match INCLUDED_MOTION_TYPES")
    if any(r["num_clips"] == 0 for r in selected):
        raise ValueError("Some selected videos are shorter than one complete clip")

    print(f"Manifest: {len(all_records)} videos; selected: {len(selected)} videos")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Preparing {sum(r['num_clips'] for r in selected):,} clips of {CLIP_LENGTH} frames")
    # Saved clips are only reusable with the same flow settings.
    summary_path = OUTPUT_DIR / "summary.json"
    if summary_path.exists() and not OVERWRITE_CLIPS:
        with summary_path.open(encoding="utf-8") as f:
            previous = json.load(f)
        expected_flow = {"pair_gap": 1, "pyr_scale": FLOW_PYR_SCALE,
                         "levels": FLOW_LEVELS, "winsize": FLOW_WINSIZE,
                         "iterations": FLOW_ITERATIONS, "poly_n": FLOW_POLY_N,
                         "poly_sigma": FLOW_POLY_SIGMA}
        if (previous.get("farneback") != expected_flow
                or previous.get("clip_length") != CLIP_LENGTH
                or previous.get("image_size_wh") != list(IMAGE_SIZE)):
            raise ValueError("Saved clips use different processing settings. "
                             "Set OVERWRITE_CLIPS=True to regenerate them.")

    scene_splits = choose_scene_splits(selected)
    extract_selected_videos(selected, all_records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    futures = {}
    all_rows = []
    failed = []
    total_clips = sum(r["num_clips"] for r in selected)
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for record in selected:
            future = executor.submit(process_video, record, scene_splits[record["alias"]])
            futures[future] = record
        with tqdm(total=total_clips, desc="Processing clips", unit="clip") as bar:
            for future in as_completed(futures):
                record = futures[future]
                try:
                    rows = future.result()
                    all_rows.extend(rows)
                    bar.update(len(rows))
                except Exception as exc:
                    failed.append((record["source_file"], str(exc)))
                    print(f"\nFAILED {record['source_file']}: {exc}")

    if failed:
        print(f"\n{len(failed)} videos failed. Fix the problem and rerun to resume.")
        raise RuntimeError("Incomplete processing; not writing dataset indices")

    all_rows.sort(key=lambda r: (r["source_file"], r["clip_index"]))
    if len(all_rows) != total_clips:
        raise RuntimeError("Clip count mismatch; not writing dataset indices")
    if any(scene_splits[row["alias"]] != row["split"] for row in all_rows):
        raise RuntimeError("Scene split leakage detected")

    columns = ["clip_id", "file", "source_file", "alias", "motion_type", "split",
               "clip_index", "first_frame", "last_frame", "mean_motion",
               "p90_motion", "p99_motion"]
    write_csv(OUTPUT_DIR / "index.csv", all_rows, columns)
    for split in SPLITS:
        write_csv(OUTPUT_DIR / f"{split}.csv",
                  [r for r in all_rows if r["split"] == split], columns)

    scene_rows = []
    for alias, split in sorted(scene_splits.items()):
        videos = [r for r in selected if r["alias"] == alias]
        scene_rows.append({"alias": alias, "split": split, "num_videos": len(videos),
                           "num_clips": sum(r["num_clips"] for r in videos)})
    write_csv(OUTPUT_DIR / "scene_splits.csv", scene_rows,
              ["alias", "split", "num_videos", "num_clips"])

    summary = {
        "archive": str(ZIP_PATH.relative_to(REPO)),
        "manifest": str(MANIFEST_PATH.relative_to(REPO)),
        "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        "image_size_wh": list(IMAGE_SIZE),
        "clip_length": CLIP_LENGTH,
        "capture_fps": 2000,
        "farneback": {"pair_gap": 1, "pyr_scale": FLOW_PYR_SCALE,
                      "levels": FLOW_LEVELS, "winsize": FLOW_WINSIZE,
                      "iterations": FLOW_ITERATIONS, "poly_n": FLOW_POLY_N,
                      "poly_sigma": FLOW_POLY_SIGMA},
        "targets": {"motion_magnitude": "mean of 64 vector magnitudes, px/frame",
                    "flow_uv": "mean horizontal/vertical flow, px/frame"},
        "included_motion_types": list(INCLUDED_MOTION_TYPES),
        "split_target_ratios": list(TARGET_SPLIT_RATIOS),
        "scene_splits_file": str(SCENE_SPLITS_PATH.relative_to(REPO)),
        "scene_splits_sha256": hashlib.sha256(SCENE_SPLITS_PATH.read_bytes()).hexdigest(),
        "splits": {
            split: {"scenes": sum(x["split"] == split for x in scene_rows),
                    "videos": sum(x["num_videos"] for x in scene_rows if x["split"] == split),
                    "clips": sum(x["split"] == split for x in all_rows)}
            for split in SPLITS},
        "num_videos": len(selected),
        "num_clips": len(all_rows),
    }
    summary_path = OUTPUT_DIR / "summary.json"
    temp = summary_path.with_suffix(".json.part")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    temp.replace(summary_path)

    print("\nFinished:")
    for split, values in summary["splits"].items():
        pct = 100 * values["clips"] / len(all_rows)
        print(f"  {split:5s}: {values['scenes']:2d} scenes, "
              f"{values['videos']:3d} videos, {values['clips']:5d} clips ({pct:.1f}%)")
    print(f"Indices and summary: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
