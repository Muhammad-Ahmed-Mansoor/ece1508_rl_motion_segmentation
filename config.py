"""All settings of the project, in one place.

Constants that describe the data, the sensor and the metrics are module-level names. Settings that
a training stage may change are dataclass fields; every stage saves its dataclass to config.json in
its output folder (run_training.py).
"""

from dataclasses import dataclass
from pathlib import Path

# ---- folders -------------------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"            # clips/*.npz and train.csv, val.csv, test.csv
RAW_ZIP = DATA_DIR / "raw" / "I2-2000fps_data.zip"  # the original archive
MANIFEST_FILE = DATA_DIR / "video_manifest.csv"   # every video: scene name (alias), motion type, frames
SCENE_SPLITS_FILE = DATA_DIR / "scene_splits.csv"  # scene name -> train / val / test
EXCLUSIONS_FILE = DATA_DIR / "train_exclusions.csv"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"      # the provided checkpoints (never written)
RESULTS_DIR = PROJECT_DIR / "results"             # run_evaluation.py: tables and figures
OUTPUTS_DIR = PROJECT_DIR / "outputs"             # run_training.py: one folder per training stage

# ---- dataset preparation (prepare_dataset.py) -----------------------------------------------------
IMAGE_SIZE = (256, 128)             # width, height of the processed frames
INCLUDED_MOTION_TYPES = ("foreground",)
# Farneback optical flow between consecutive 256x128 frames (OpenCV calcOpticalFlowFarneback).
FARNEBACK = {"pyr_scale": 0.5, "levels": 4, "winsize": 15, "iterations": 4, "poly_n": 7, "poly_sigma": 1.5,
             "flags": 0}
SPLITS = ("train", "val", "test")
SPLIT_COLUMNS = ("clip_id", "file", "source_file", "alias", "motion_type", "split", "clip_index",
                 "first_frame", "last_frame", "mean_motion", "p90_motion", "p99_motion")

# ---- data -------------------------------------------------------------------------------------------
T = 65                  # frames per clip = sensor steps per exposure (65 frames at 2000 fps)
H = 128
W = 256
GAMMA = 2.2             # linear light L = (frame / 255) ** GAMMA
PIXEL_MAX = 255.0
TAU = 0.10              # px/frame: a pixel with a larger true magnitude counts as moving (loss)
TARGET_SCALE = 2.7889   # the network predicts magnitudes in units of px/frame / TARGET_SCALE

# ---- sensor (sensor.py) -------------------------------------------------------------------------------
# Per pixel and step: a reset R, an exposure E and one of 8 absolute threshold levels (charge units:
# one full-scale frame of light = 1). The bit is [charge >= 65 * level]. The levels are log-spaced.
LEVELS = (7.012485002633184e-05, 0.00016944174421951175, 0.0004094197938684374, 0.0009892755188047886,
          0.002390373032540083, 0.005775826517492533, 0.01395605131983757, 0.03372181951999664)
N_LEVELS = len(LEVELS)
TILE = 16               # one 16x16 tile of codes per step, repeated over the frame
N_CODE_CHANNELS = 4     # network input per step: (bit, R, E, level)

# ---- random codes (codes.py) ----------------------------------------------------------------------------
# Per clip: p = 0 with prob P_ZERO_RESET else U(0, P_MAX); q = 1 with prob P_FULL_EXPOSURE else
# U(Q_MIN, 1); c ~ U(C_RANGE). Per tile position and step: R ~ Bern(p), E ~ Bern(q),
# u = clip(c + U(0, 1) - 0.5, 0, 1), target fraction 2^(-8u), level by the reachability rule.
P_ZERO_RESET = 0.2
P_MAX = 0.5
P_FULL_EXPOSURE = 0.5
Q_MIN = 0.5
C_RANGE = (0.0, 1.0)
LOG_OCTAVES = 8.0
BEST_FIXED = (0.5, 1.0, 0.4)        # (p, q, c) chosen by the sweep (fixed_sweep.py) on training clips

# Seeds of the evaluation codes: seed = base + DRAW_SEED_STRIDE * draw + row of the clip in its split
# CSV, so the codes of a clip never depend on the batch size or on the other clips.
RANDOM_CODES_SEED_BASE = 10_000_000
FIXED_CODES_SEED_BASE = 11_000_000
DRAW_SEED_STRIDE = 100_000
EVAL_DRAWS = 2

# ---- augmentation (augment.py) ----------------------------------------------------------------------------
# "full": flips, time reversal and static clips (network and learned-tile training).
# "flips_reverse": flips and time reversal (PPO rollouts; never static clips).
AUGMENT_MODES = ("flips_reverse", "full")
TIME_REVERSAL_PROB = 0.5        # per clip: reverse the frame order, negate u and v
STATIC_CLIP_FRACTION = 0.1      # per clip: one random frame repeated 65 times, label all zero

# ---- soft Dice score (metrics.py) ------------------------------------------------------------------------
# Soft membership of a magnitude x (px/frame) at threshold tau: clamp((x - tau/2) / tau, 0, 1).
DICE_THRESHOLDS = (0.1, 0.4, 1.6)
DICE_WEIGHTS = (0.6, 0.2, 0.2)
DICE_MIN_COUNT = 1.0            # a threshold is skipped when both soft counts are below one pixel
DICE_EPS = 1e-12                # only guards 0 / 0
# Time weight w(t), t = 1..65: piecewise linear through these (step, weight) knots, normalized to
# sum 1: 0 up to t = 6, rising to 1 at t = 16, 1 until t = 32, falling to 0.6 at t = 65.
TIME_WEIGHT_KNOTS = ((1, 0.0), (6, 0.0), (16, 1.0), (32, 1.0), (65, 0.6))
DICE_REPORT_STEPS = (16, 32, 65)    # steps at which the Dice of each threshold is reported

# ---- evaluation ----------------------------------------------------------------------------------------------
EVAL_BATCH = 8          # clips per batch (the policy's sampling seeds depend on it)
STEP_CHUNK = 8          # query steps per forward pass in open-loop evaluation
FIGURE_CLIP = 0         # the clip shown in each evaluation's example figure
FIGURE_STEPS = (16, 32, 65)

# ---- best fixed statistics (fixed_sweep.py) --------------------------------------------------------------
@dataclass
class SweepConfig:
    """The grid search over fixed statistics (p, q, c): 5 x 5 x 11 settings."""
    p_levels: tuple = (0.0, 0.125, 0.25, 0.375, 0.5)
    q_levels: tuple = (0.5, 0.625, 0.75, 0.875, 1.0)
    c_levels: tuple = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    coarse_clips: int = 135     # coarse pass: evenly spaced training clips, 1 draw
    top_clips: int = 270        # the top settings: training clips (2 draws) and the validation split
    top_k: int = 5
    val_clips: int = 0          # > 0: evenly spaced subset of the validation split (--quick only)


# ---- network (network.py, losses.py) ----------------------------------------------------------------------------
BASE_WIDTH = 28         # U-Net widths 28, 56, 112, 224
CHARB_EPS = 1e-3        # Charbonnier loss


@dataclass
class NetworkConfig:
    """Training of the motion network on random codes (train_network.py)."""
    seed: int = 0
    batch: int = 16
    epochs: float = 240.0
    steps: int = 0              # > 0 overrides the epoch budget (--quick)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.03   # linear warmup, then cosine decay to 0
    grad_clip: float = 1.0
    k_train: int = 4            # random query steps per clip per update
    uv_weight: float = 0.25
    augment: str = "full"
    n_val: int = 20             # validations over the run; best.pt = best validation dice_time
    max_clips: int = 0          # > 0: evenly spaced subset of clips (--quick only)
    compile: bool = True
    bf16: bool = True
    checkpoint_minutes: float = 20.0
    keep_checkpoints: int = 2


@dataclass
class LearnedTileConfig:
    """A 16x16 code tile learned jointly with a network trained from scratch (train_learned_tile.py)."""
    seed: int = 0
    batch: int = 16
    epochs: float = 240.0
    steps: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.03
    grad_clip: float = 1.0
    k_train: int = 4
    uv_weight: float = 0.25
    augment: str = "full"
    tile_lr: float = 1e-2       # tile parameters: their own AdamW group without weight decay
    tile_temp: float = 1.0      # straight-through temperature of the reset and exposure logits
    tile_s: float = 0.5         # width of the comparator surrogate (natural-log charge units)
    tile_freeze: float = 0.2    # the tile is frozen for this final fraction of training
    tile_p: float = 0.5         # initial random draw: P(reset), P(exposure)
    tile_q: float = 0.75
    n_val: int = 20
    max_clips: int = 0
    compile: bool = True
    bf16: bool = True
    checkpoint_minutes: float = 20.0
    keep_checkpoints: int = 2


# ---- PPO (ppo_env.py, ppo_policy.py, train_ppo.py) ------------------------------------------------------------
# Reward after step t: "dice" w(t) * soft Dice(t); "mse" -w(t) * MSE(t), with MSE(t) the mean over the
# clip's pixels of (predicted - true magnitude)^2 in (px/frame)^2.
REWARDS = ("dice", "mse")
ACTION_DIMS = (2, 2, N_LEVELS)      # per tile position: reset, exposure, level
POLICY_RESET_PROB = 0.5             # the untrained policy: P(R) 0.5, P(E) 0.75, uniform levels
POLICY_EXPOSURE_PROB = 0.75
POLICY_EVAL_SEED = 4_000_000        # sampled evaluation: seed = base + DRAW_SEED_STRIDE * draw + first row of the batch


@dataclass
class PPOConfig:
    """PPO training with a co-trained network (train_ppo.py)."""
    seed: int = 0
    reward: str = "dice"                 # REWARDS
    init_network: str = "checkpoints/random_codes_network.pt"
    max_hours: float = 4.45
    n_envs: int = 16                     # training clips stepped together; one rollout = one episode each
    augment: str = "flips_reverse"
    # PPO (stable-baselines3)
    n_steps: int = T
    batch_size: int = 260
    n_epochs: int = 4
    learning_rate: float = 1e-4
    clip_range: float = 0.2
    gamma: float = 1.0
    gae_lambda: float = 0.95
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.02926017204299569   # 3 x the median approx_kl of 20 iterations without a limit
    hidden: int = 64                     # the policy body's two circular 3x3 conv layers
    critic_hidden: int = 32              # the critic's conv before global pooling
    # Co-training of the network: one AdamW step per rollout on the rollout's own 16 code histories
    net_lr: float = 1e-4
    net_weight_decay: float = 1e-4
    net_grad_clip: float = 1.0
    k_train: int = 4
    uv_weight: float = 0.25
    # Evaluation and checkpoints
    eval_every_minutes: float = 15.0
    bf16: bool = True
    checkpoint_minutes: float = 20.0
    keep_checkpoints: int = 2
    max_clips: int = 0                   # --quick only: limit both splits


# ---- training pipeline (run_training.py) -------------------------------------------------------------------
STAGES = ("network", "sweep", "tiles", "ppo")
SEEDS = (0, 1, 2)
# --quick: a short run of every stage, to check that the pipeline works end to end.
QUICK_CLIPS = 32                # clips per split
QUICK_STEPS = 30                # network and learned-tile updates
QUICK_VALIDATIONS = 2           # validations per network or learned-tile run
QUICK_PPO_HOURS = 0.07          # includes 0.05 h kept for the final evaluation
QUICK_SWEEP = SweepConfig(p_levels=(0.25, 0.5), q_levels=(0.75, 1.0), c_levels=(0.3, 0.5), coarse_clips=QUICK_CLIPS,
                          top_clips=QUICK_CLIPS, top_k=2, val_clips=QUICK_CLIPS)
