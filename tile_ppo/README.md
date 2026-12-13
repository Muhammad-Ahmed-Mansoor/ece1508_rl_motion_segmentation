# Learning exposure codes for motion sensing with PPO

A coded-exposure sensor takes 65 sub-frames of a scene filmed at 2000 frames per second. At every
sub-frame each pixel gets three code bits: reset R (empty the stored charge), exposure E (add this
sub-frame's light) and a threshold level (one of 8 fixed, log-spaced levels). The sensor outputs a
single bit per pixel per sub-frame: whether the stored charge has reached the level. A neural network (a
U-Net) reads the bits and the codes seen so far and predicts, after every sub-frame, how fast each
pixel moves (the optical-flow magnitude, in pixels per frame).

The codes are one 16x16 tile per sub-frame, repeated over the whole frame. The question is whether a
reinforcement-learning policy that adapts the codes to what the network has seen so far predicts
motion better than codes chosen in advance. The project compares four ways of choosing the codes:

1. **Random codes**: random statistics per clip; each level is moved to one the pixel can actually reach.
2. **Best fixed statistics**: the best constant reset rate p, exposure rate q and threshold centre c,
   found by a grid search on training clips.
3. **Learned tile**: one fixed 16x16 x 65 tile learned by gradient descent (straight-through
   estimators) jointly with a network trained from scratch.
4. **PPO policy**: a policy (stable-baselines3 PPO) that picks each sub-frame's tile from what the
   network has seen so far, while the network is co-trained on the policy's own codes. Two rewards
   are compared: the time-weighted soft Dice score of the prediction ("dice") and the negative
   time-weighted mean squared error of the predicted magnitude ("mse"). The policy's actions are
   sampled, in training and in evaluation.

The headline metric is **dice_time**: a soft Dice score of the predicted motion map at thresholds of
0.1, 0.4 and 1.6 px/frame, averaged over sub-frames with weights that favour sub-frames 16 to 32,
and averaged over clips per scene and then over scenes. ISNR at sub-frame 65 and an RMSE-based score
are also reported.

## Files

| File | What it does |
|---|---|
| `prepare_dataset.py` | Builds the dataset from the original archive with one command: video extraction, 65-frame clips with Farneback labels, index and split CSVs |
| `run_evaluation.py` | Evaluates the provided checkpoints: every reported row on the validation or test split; table, JSON and anytime figure |
| `run_training.py` | The full training pipeline, in order: network, fixed-statistics sweep, learned tiles, PPO |
| `config.py` | Every setting: paths, sensor, codes, metrics, and one dataclass per training stage |
| `dataset.py` | Loads a split into GPU memory; scene-balanced sampling; linear light |
| `augment.py` | Label-exact augmentation: flips, time reversal, static clips |
| `sensor.py` | The sensor simulator and the reachability rule for threshold levels |
| `codes.py` | Code generators: random codes, fixed statistics, a fixed tile |
| `network.py` | The motion network (U-Net with direction and magnitude outputs) and the policy's observation |
| `losses.py` | The network's training loss and one training step |
| `metrics.py` | Soft Dice score, time weights, ISNR, score, and the averaging over draws, clips and scenes |
| `evaluate.py` | Open-loop (fixed codes) and closed-loop (PPO policy) evaluation, and checkpoint loading |
| `train_network.py` | Stage 1: trains the network on random codes |
| `fixed_sweep.py` | Stage 2: the best-fixed-statistics grid search |
| `learned_tile.py` | The learned tile and its straight-through estimators |
| `train_learned_tile.py` | Stage 3: trains a tile jointly with a network |
| `ppo_env.py` | The code-selection task as a stable-baselines3 VecEnv, with the two rewards |
| `ppo_policy.py` | The PPO policy (actor-critic with circular convolutions) and its action distribution |
| `train_ppo.py` | Stage 4: PPO training with network co-training, periodic evaluation and checkpoints |
| `plots.py` | The figure functions (the only file that imports matplotlib) |
| `runlog.py` | Output folders: config, checkpoints every 20 minutes and resuming, CSV logs, progress lines |
| `environment.yml` | The conda environment, with pinned versions |
| `data/video_manifest.csv` | Every video in the original dataset: scene name, motion type, frame count |
| `data/scene_splits.csv` | Which scenes are training, validation and test |
| `data/train_exclusions.csv` | 4 training clips left out because their optical-flow labels are broken |
| `checkpoints/` | The trained weights behind the reported numbers (below) |

## Setup

```
conda env create -f environment.yml
conda activate coded-motion
```

A GPU with CUDA is needed for evaluation and training.

## Dataset preparation

The dataset is I2-2000FPS (2000 frames per second videos at 1024x512). Put the original archive at
`data/raw/I2-2000fps_data.zip`, then run:

```
python prepare_dataset.py
```

This extracts the 109 foreground videos, cuts 2,767 clips into `data/processed/clips/*.npz` and
writes `data/processed/{index,train,val,test}.csv`. Steps whose outputs already exist are skipped,
so an interrupted run can simply be started again. Optional flags: `--zip` (the archive),
`--out` (the output folder, default `data/processed/`), `--workers` (parallel processes, default 32)
and `--only <clip id> ...` (prepare only these clips, for a spot check; the CSVs, which list every
clip, are then not written).

Each video is cut into non-overlapping 65-frame clips. Each frame is resized to 256x128 with area
interpolation and converted to grey. The labels are the Farneback optical flow between consecutive
frames, averaged over the 64 frame pairs. The magnitude label is the mean of the per-pair magnitudes;
the (u, v) label is the mean flow. The splits are by scene: 2,080 training clips (2,076 used), 270
validation and 417 test clips.

## Quick start: check the reported results

```
python run_evaluation.py --split val     # about 6 minutes on one GPU
python run_evaluation.py --split test    # about 6 minutes
```

The processed dataset is read from `data/processed/` (where `prepare_dataset.py` writes it); give
another location with `--data`, for example
`python run_evaluation.py --split val --data /path/to/processed`.

Each command prints the table and writes `table.csv`, `results.json` (every metric, including the
soft Dice curve over the 65 steps) and `anytime.png` (soft Dice against step for random codes, best
fixed, the best learned tile and the best PPO policy, both chosen on validation) into
`results/<split>/` (or `--out`). Every method is scored with its own network on all 65 steps of every
clip. Random codes and fixed statistics use 2 seeded code draws per clip, PPO policies 2 seeded
sampling draws, and a learned tile (deterministic) 1 draw. The seeds depend only on the clip's row
in its split CSV, so the numbers are exactly reproducible. Expected output:

Validation (270 clips, 7 scenes; PPO: the policy at the end of training):

| row | dice_time | ISNR65 | score |
|---|---|---|---|
| random_codes | 0.4999 | 7.17 | 46.69 |
| best_fixed (p 0.5, q 1, c 0.4) | 0.5222 | 7.69 | 50.05 |
| learned_tile_seed0 | 0.4664 | 8.28 | 48.52 |
| learned_tile_seed1 | 0.5914 | 9.91 | 58.00 |
| learned_tile_seed2 | 0.5154 | 8.36 | 48.95 |
| ppo_dice_seed0 | 0.5045 | 7.46 | 48.28 |
| ppo_dice_seed1 | 0.5123 | 7.66 | 49.60 |
| ppo_dice_seed2 | 0.4762 | 6.98 | 47.04 |
| ppo_mse_seed0 | 0.5029 | 7.51 | 47.89 |
| ppo_mse_seed1 | 0.5019 | 7.48 | 49.15 |
| ppo_mse_seed2 | 0.5180 | 7.49 | 49.41 |
| learned_tile_mean | 0.5244 ± 0.0630 | 8.85 | 51.82 |
| ppo_dice_mean | 0.4977 ± 0.0190 | 7.37 | 48.31 |
| ppo_mse_mean | 0.5076 ± 0.0090 | 7.49 | 48.81 |

Test (417 clips, 4 scenes; only the rows of the single test pass, see below):

| row | dice_time | ISNR65 | score |
|---|---|---|---|
| random_codes | 0.5625 | 5.14 | 36.19 |
| best_fixed (p 0.5, q 1, c 0.4) | 0.6099 | 6.33 | 44.58 |
| learned_tile_seed0 | 0.5062 | 5.92 | 38.86 |
| learned_tile_seed1 | 0.6054 | 7.48 | 49.74 |
| learned_tile_seed2 | 0.5536 | 7.09 | 42.77 |
| ppo_mse_seed0 | 0.5801 | 5.62 | 39.21 |
| ppo_mse_seed1 | 0.5885 | 6.37 | 44.13 |
| ppo_mse_seed2 | 0.6000 | 6.20 | 44.46 |
| learned_tile_mean | 0.5551 ± 0.0496 | 6.83 | 43.79 |
| ppo_mse_mean | 0.5895 ± 0.0100 | 6.07 | 42.60 |

Means are over the 3 seeds, ± the standard deviation over seeds.

## How the reward was chosen, and the test split

The two PPO rewards were compared on the validation split only: the mean over the 3 seeds of the
final sampled policy's dice_time, 0.5076 for "mse" and 0.4977 for "dice", so "mse" was chosen. The
test split was then evaluated once, for random codes, best fixed, the three learned tiles and the
three "mse" policies. `run_evaluation.py --split test` evaluates exactly these rows.

## Full training

```
python run_training.py                                # every stage, seeds 0, 1, 2, on GPU 0
python run_training.py --stages network sweep         # only some stages
python run_training.py --stages tiles ppo --seeds 1 --gpu 2
python run_training.py --quick                        # a short run of every stage (about 10 minutes)
```

Flags: `--stages` (network, sweep, tiles, ppo), `--seeds`, `--gpu`, `--out` (default `outputs/`;
`outputs/quick/` with `--quick`), `--quick` and `--data` (the processed dataset, default
`data/processed/`). The stages run in order:

| Stage | What | Output folder | GPU time |
|---|---|---|---|
| network | the motion network on random codes (240 epochs) | `outputs/network/` | about 1 h |
| sweep | best fixed statistics with that network (275 settings) | `outputs/fixed_sweep/` | about 1 h |
| tiles | a learned tile and its network, per seed | `outputs/learned_tile_seedK/` | about 1.25 h per seed |
| ppo | PPO with each reward, per seed, from the network of stage 1 | `outputs/ppo_<reward>_seedK/` | 4.45 h per run (a time limit), 6 runs |

That is about 32 GPU hours for everything; runs on different GPUs can share the work (for example
one `--seeds` value per GPU, after the network stage). The training stages need up to about 20 GB of GPU memory.
Training is not bit-reproducible: the network initialization, `torch.compile` and some GPU
operations are not deterministic, so retrained models give similar but not identical numbers. The
evaluation of the provided checkpoints is exactly reproducible.

Each stage writes its config, checkpoints and training logs (CSV) to its own folder, and saves a
checkpoint every 20 minutes. A stage whose folder already holds its final file is skipped, and an
interrupted stage continues from its newest checkpoint, so the same command can simply be run again.
The output folder is separate from `checkpoints/`, which training never writes. A trained stage's
inference file has the format of the provided checkpoints: `network/best_network.pt`,
`learned_tile_seedK/best_tile.pt` and `ppo_<reward>_seedK/final_policy.pt`.

## Checkpoints

Inference-only weights (no optimizer states), in `checkpoints/`:

| File | Size | Contents |
|---|---|---|
| `random_codes_network.pt` | 6.3 MB | the network trained on random codes (best validation dice_time); used by random codes, fixed statistics and as the start of every PPO run |
| `learned_tile_seed0.pt`, `learned_tile_seed1.pt`, `learned_tile_seed2.pt` | 6.5 MB each | a learned tile (exact codes: reset, exposure, level, each 65 x 16 x 16) and the network trained with it (best validation dice_time) |
| `ppo_dice_seed0.pt`, `ppo_dice_seed1.pt`, `ppo_dice_seed2.pt` | 6.7 MB each | a PPO policy trained with the "dice" reward and its co-trained network at the end of training (4.45 h) |
| `ppo_mse_seed0.pt`, `ppo_mse_seed1.pt`, `ppo_mse_seed2.pt` | 6.7 MB each | the same with the "mse" reward |

## Where the code writes to disk

| Script | Path | File types |
|---|---|---|
| `prepare_dataset.py` | `<out>/videos/{train,test}/*.mp4` (default `<out>` = `data/processed/`) | videos |
| `prepare_dataset.py` | `<out>/clips/*.npz` (via a temporary `*.npz.part`) | NPZ arrays |
| `prepare_dataset.py` | `<out>/{index,train,val,test}.csv` | CSV |
| `run_evaluation.py` | `results/<split>/` (or `--out`): `table.csv`, `results.json`, `anytime.png` | CSV, JSON, PNG |
| `run_training.py`, stage network | `outputs/network/`: `config.json`, `metrics.csv`, `val.csv`, `val/step*.json`, `val/step*.png`, `ckpt_*.pt`, `best.pt`, `best_network.pt`, `final.pt` | JSON, CSV, PNG, checkpoints |
| `run_training.py`, stage sweep | `outputs/fixed_sweep/`: `config.json`, `coarse.csv`, `top.csv`, `winner.json`, `val_*.json`, `val_*.png` | JSON, CSV, PNG |
| `run_training.py`, stage tiles | `outputs/learned_tile_seedK/`: as stage network, with `best_tile.pt` instead of `best_network.pt` | JSON, CSV, PNG, checkpoints |
| `run_training.py`, stage ppo | `outputs/ppo_<reward>_seedK/`: `config.json`, `progress.csv` (and `progress_resume_*.csv` after a resume), `eval.csv`, `eval/iter*.json`, `eval/iter*.png`, `ckpt_*.pt`, `final.pt`, `final_policy.pt` | JSON, CSV, PNG, checkpoints |

Checkpoints are written to a temporary `*.tmp` file first and then renamed; of the periodic
`ckpt_*.pt` files only the newest two are kept (older ones are deleted). `outputs/` is
`outputs/quick/` with `--quick`, or `--out`. Progress lines go to the terminal only. No script writes
anywhere else; the libraries keep their own caches (for example `torch.compile`'s).
