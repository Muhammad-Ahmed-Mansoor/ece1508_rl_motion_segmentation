"""Build the processed dataset from the original I2-2000FPS archive, with one command:

  python prepare_dataset.py

It runs three steps in order, each skipping what already exists, so an interrupted run can simply be
started again:
  1. extract  copy the foreground videos listed in data/video_manifest.csv out of the original ZIP
              into <out>/videos/ (only videos that still have clips to cut)
  2. clips    cut every video into non-overlapping 65-frame clips; per clip, resize each frame to
              256x128 (area interpolation) and convert it to grey, then compute the optical-flow
              labels with Farneback between consecutive frames: the mean flow magnitude and the mean
              flow (u, v) over the 64 frame pairs, in px/frame. One NPZ per clip in <out>/clips/:
                frames (65, 128, 256) uint8, motion_magnitude (128, 256) float32,
                flow_uv (128, 256, 2) float32
  3. index    write index.csv and train.csv / val.csv / test.csv (the split of each clip comes from
              its scene in data/scene_splits.csv), sorted by video and clip number. The row of a clip
              in its split CSV seeds its evaluation codes, so this order matters.

Options: --zip (the original archive, default data/raw/I2-2000fps_data.zip), --out (default
data/processed/), --workers (parallel processes for the clips) and --only <clip id> ... (prepare
only these clips, for a spot check; the index step is then skipped, because the CSVs list every
clip). Writes only into --out.
"""

import argparse
import csv
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import config

T = config.T


def read_manifest():
    """The videos of the included motion types: dicts with source_file, alias, motion_type, num_clips."""
    videos = []
    with open(config.MANIFEST_FILE, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["motion_type"].strip().lower() not in config.INCLUDED_MOTION_TYPES:
                continue
            frames = int(row["num_frames"])
            videos.append({"source_file": row["source_file"].strip(), "alias": row["alias"].strip(),
                           "motion_type": row["motion_type"].strip().lower(), "num_clips": frames // T})
    return videos


def read_scene_splits():
    """Scene name (alias) -> "train", "val" or "test"."""
    with open(config.SCENE_SPLITS_FILE, newline="") as f:
        return {row["alias"]: row["split"] for row in csv.DictReader(f)}


def clip_id(source_file, index):
    """"train/train_00057.mp4", 15 -> "train_train_00057_clip0015"."""
    parent, filename = source_file.split("/")
    return f"{parent}_{Path(filename).stem}_clip{index:04d}"


def clip_ids(video):
    """The ids of all clips of one video."""
    ids = []
    for index in range(video["num_clips"]):
        ids.append(clip_id(video["source_file"], index))
    return ids


def videos_with_missing_clips(out_dir, only):
    """The videos that have at least one clip without its NPZ (among the clip ids in `only`, if given)."""
    videos = []
    for video in read_manifest():
        for cid in clip_ids(video):
            if only and cid not in only:
                continue
            if not (out_dir / "clips" / f"{cid}.npz").exists():
                videos.append(video)
                break
    return videos


# ---- extract ----------------------------------------------------------------------------------------------
def extract_videos(zip_path, video_dir, videos):
    """Copy the given videos out of the ZIP (whatever wrapper folders it has) into video_dir."""
    wanted = set(v["source_file"] for v in videos)
    if not wanted:
        return
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            parts = name.split("/")
            if info.is_dir() or len(parts) < 2:
                continue
            source = "/".join(parts[-2:])           # e.g. "train/train_00057.mp4"
            if source not in wanted:
                continue
            target = video_dir / source
            if target.is_file() and target.stat().st_size == info.file_size:
                continue                            # already extracted
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            wanted.discard(source)
            print(f"extracted {source}", flush=True)


# ---- clips ---------------------------------------------------------------------------------------------------
def read_clip_frames(video_path, first_frame):
    """65 frames from first_frame on: resized to 256x128 (area), then grey. (65, 128, 256) uint8."""
    width, height = config.IMAGE_SIZE
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    frames = np.empty((T, height, width), np.uint8)
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
        for j in range(T):
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError(f"cannot decode frame {first_frame + j} of {video_path}")
            small = cv2.resize(bgr, config.IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            frames[j] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    finally:
        capture.release()
    return frames


def flow_labels(frames):
    """Farneback flow between frames i and i + 1 for the 64 pairs. Returns the mean magnitude
    (H, W) and the mean flow (H, W, 2), float32, px/frame. The magnitude is averaged per pair, so
    motion that reverses direction still counts."""
    height, width = frames.shape[1:]
    sum_magnitude = np.zeros((height, width), np.float32)
    sum_uv = np.zeros((height, width, 2), np.float32)
    for i in range(T - 1):
        flow = cv2.calcOpticalFlowFarneback(frames[i], frames[i + 1], None, **config.FARNEBACK)
        sum_uv += flow
        sum_magnitude += np.hypot(flow[..., 0], flow[..., 1])
    return sum_magnitude / (T - 1), sum_uv / (T - 1)


def save_clip(path, frames, magnitude, uv):
    """Write to a temporary file first, so an interrupted run never leaves a half-written clip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, frames=frames, motion_magnitude=magnitude, flow_uv=uv)
    os.replace(tmp, path)


def process_video(video, video_dir, out_dir, only):
    """Write the NPZ of every clip of one video (or only the clip ids in `only`, if given)."""
    cv2.setNumThreads(1)                # many worker processes; one OpenCV thread each
    done = 0
    for index in range(video["num_clips"]):
        cid = clip_id(video["source_file"], index)
        if only and cid not in only:
            continue
        path = out_dir / "clips" / f"{cid}.npz"
        if path.exists():
            continue
        frames = read_clip_frames(video_dir / video["source_file"], index * T)
        magnitude, uv = flow_labels(frames)
        if not (np.isfinite(magnitude).all() and np.isfinite(uv).all()):
            raise RuntimeError(f"non-finite flow in {cid}")
        save_clip(path, frames, magnitude, uv)
        done += 1
    return done


def make_clips(videos, video_dir, out_dir, workers, only):
    """Write the NPZ of every clip of the given videos (or only the clip ids in `only`), one process
    per video."""
    if not videos:
        return
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(process_video, v, video_dir, out_dir, only) for v in videos]
        total = 0
        for future in futures:
            total += future.result()
    print(f"wrote {total} clips to {out_dir / 'clips'}")


# ---- index ---------------------------------------------------------------------------------------------------
def motion_scores(magnitude):
    """Descriptive statistics of a clip's label, stored in the CSVs (not used for training)."""
    return {"mean_motion": round(float(np.mean(magnitude)), 8),
            "p90_motion": round(float(np.percentile(magnitude, 90)), 8),
            "p99_motion": round(float(np.percentile(magnitude, 99)), 8)}


def clip_row(video, index, split, out_dir):
    """The CSV row of one clip, with its motion statistics read from its NPZ."""
    cid = clip_id(video["source_file"], index)
    with np.load(out_dir / "clips" / f"{cid}.npz") as clip:
        scores = motion_scores(clip["motion_magnitude"])
    row = {"clip_id": cid, "file": f"clips/{cid}.npz", "source_file": video["source_file"],
           "alias": video["alias"], "motion_type": video["motion_type"], "split": split,
           "clip_index": index, "first_frame": index * T, "last_frame": (index + 1) * T - 1}
    row.update(scores)
    return row


def write_csv(path, rows):
    """Write rows with the split CSV columns."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=config.SPLIT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_index(out_dir):
    """index.csv and one CSV per split, sorted by video and clip number (skipped if all exist)."""
    names = ["index"] + list(config.SPLITS)
    if all((out_dir / f"{name}.csv").exists() for name in names):
        return
    splits = read_scene_splits()
    videos = sorted(read_manifest(), key=lambda v: v["source_file"])
    rows = []
    for video in videos:
        for index in range(video["num_clips"]):
            rows.append(clip_row(video, index, splits[video["alias"]], out_dir))
    write_csv(out_dir / "index.csv", rows)
    for split in config.SPLITS:
        split_rows = [row for row in rows if row["split"] == split]
        write_csv(out_dir / f"{split}.csv", split_rows)
        print(f"{split}: {len(split_rows)} clips")


def main():
    """Extract, cut the clips, write the CSVs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=config.RAW_ZIP, help="the original archive")
    ap.add_argument("--out", type=Path, default=config.PROCESSED_DIR, help="output folder")
    ap.add_argument("--workers", type=int, default=32, help="parallel processes for the clips")
    ap.add_argument("--only", nargs="+", default=None, help="clip ids: prepare only these clips (spot check)")
    args = ap.parse_args()
    only = set(args.only) if args.only else None
    video_dir = args.out / "videos"
    videos = videos_with_missing_clips(args.out, only)
    print(f"{len(videos)} videos have clips to cut", flush=True)
    extract_videos(args.zip, video_dir, videos)
    make_clips(videos, video_dir, args.out, args.workers, only)
    if only:
        print("--only: the index and split CSVs are not written (they list every clip)")
    else:
        make_index(args.out)


if __name__ == "__main__":
    main()
