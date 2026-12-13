"""All settings in one place. Constants for the data, the sensor and the metrics are module-level
names; settings a training stage may change are dataclass fields, saved to config.json in the stage's
output folder. Most settings are explained in the module that uses them.

An evaluation code seed is base + DRAW_SEED_STRIDE * draw + the clip's row in its split CSV.
BEST_FIXED is the (p, q, c) chosen by the sweep on training clips. checkpoints/ is never written.
"""

from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_ZIP = DATA_DIR / "raw" / "I2-2000fps_data.zip"
MANIFEST_FILE = DATA_DIR / "video_manifest.csv"
SCENE_SPLITS_FILE = DATA_DIR / "scene_splits.csv"
EXCLUSIONS_FILE = DATA_DIR / "train_exclusions.csv"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

IMAGE_SIZE = (256, 128)
INCLUDED_MOTION_TYPES = ("foreground",)
FARNEBACK = {"pyr_scale": 0.5, "levels": 4, "winsize": 15, "iterations": 4, "poly_n": 7, "poly_sigma": 1.5,
             "flags": 0}
SPLITS = ("train", "val", "test")
SPLIT_COLUMNS = ("clip_id", "file", "source_file", "alias", "motion_type", "split", "clip_index",
                 "first_frame", "last_frame", "mean_motion", "p90_motion", "p99_motion")

T = 65
H = 128
W = 256
GAMMA = 2.2
PIXEL_MAX = 255.0
TAU = 0.10
TARGET_SCALE = 2.7889

LEVELS = (7.012485002633184e-05, 0.00016944174421951175, 0.0004094197938684374, 0.0009892755188047886,
          0.002390373032540083, 0.005775826517492533, 0.01395605131983757, 0.03372181951999664)
N_LEVELS = len(LEVELS)
TILE = 16
N_CODE_CHANNELS = 4

P_ZERO_RESET = 0.2
P_MAX = 0.5
P_FULL_EXPOSURE = 0.5
Q_MIN = 0.5
C_RANGE = (0.0, 1.0)
LOG_OCTAVES = 8.0
BEST_FIXED = (0.5, 1.0, 0.4)

RANDOM_CODES_SEED_BASE = 10_000_000
FIXED_CODES_SEED_BASE = 11_000_000
DRAW_SEED_STRIDE = 100_000
EVAL_DRAWS = 2

AUGMENT_MODES = ("flips_reverse", "full")
TIME_REVERSAL_PROB = 0.5
STATIC_CLIP_FRACTION = 0.1

DICE_THRESHOLDS = (0.1, 0.4, 1.6)
DICE_WEIGHTS = (0.6, 0.2, 0.2)
DICE_MIN_COUNT = 1.0
DICE_EPS = 1e-12
TIME_WEIGHT_KNOTS = ((1, 0.0), (6, 0.0), (16, 1.0), (32, 1.0), (65, 0.6))
DICE_REPORT_STEPS = (16, 32, 65)

EVAL_BATCH = 8
STEP_CHUNK = 8
FIGURE_CLIP = 0
FIGURE_STEPS = (16, 32, 65)

@dataclass
class SweepConfig:
    """Grid search over fixed statistics p, q, c, 5 x 5 x 11 settings. The top_k settings of a coarse
    pass are scored again on more training clips and on the validation split."""
    p_levels: tuple = (0.0, 0.125, 0.25, 0.375, 0.5)
    q_levels: tuple = (0.5, 0.625, 0.75, 0.875, 1.0)
    c_levels: tuple = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    coarse_clips: int = 135
    top_clips: int = 270
    top_k: int = 5
    val_clips: int = 0


BASE_WIDTH = 28
CHARB_EPS = 1e-3


@dataclass
class NetworkConfig:
    """Training of the motion network on random codes. best.pt keeps the best validation dice_time;
    steps and max_clips above 0 are for --quick."""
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
    n_val: int = 20
    max_clips: int = 0
    compile: bool = True
    bf16: bool = True
    checkpoint_minutes: float = 20.0
    keep_checkpoints: int = 2


@dataclass
class LearnedTileConfig:
    """A 16x16 code tile learned jointly with a network trained from scratch. The tile_* fields are the
    tile's own settings; the tile is frozen for the final tile_freeze fraction of training."""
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
    tile_lr: float = 1e-2
    tile_temp: float = 1.0
    tile_s: float = 0.5
    tile_freeze: float = 0.2
    tile_p: float = 0.5
    tile_q: float = 0.75
    n_val: int = 20
    max_clips: int = 0
    compile: bool = True
    bf16: bool = True
    checkpoint_minutes: float = 20.0
    keep_checkpoints: int = 2


REWARDS = ("dice", "mse")
ACTION_DIMS = (2, 2, N_LEVELS)
POLICY_RESET_PROB = 0.5
POLICY_EXPOSURE_PROB = 0.75
POLICY_EVAL_SEED = 4_000_000


@dataclass
class PPOConfig:
    """PPO training with a co-trained network. target_kl is 3 times the median approx_kl of 20
    iterations without a limit; the net_* fields are for co-training the network."""
    seed: int = 0
    reward: str = "dice"
    init_network: str = "checkpoints/random_codes_network.pt"
    max_hours: float = 4.45
    n_envs: int = 16
    augment: str = "flips_reverse"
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
    target_kl: float = 0.02926017204299569
    hidden: int = 64
    critic_hidden: int = 32
    net_lr: float = 1e-4
    net_weight_decay: float = 1e-4
    net_grad_clip: float = 1.0
    k_train: int = 4
    uv_weight: float = 0.25
    eval_every_minutes: float = 15.0
    bf16: bool = True
    checkpoint_minutes: float = 20.0
    keep_checkpoints: int = 2
    max_clips: int = 0


STAGES = ("network", "sweep", "tiles", "ppo")
SEEDS = (0, 1, 2)
QUICK_CLIPS = 32
QUICK_STEPS = 30
QUICK_VALIDATIONS = 2
QUICK_PPO_HOURS = 0.07
QUICK_SWEEP = SweepConfig(p_levels=(0.25, 0.5), q_levels=(0.75, 1.0), c_levels=(0.3, 0.5), coarse_clips=QUICK_CLIPS,
                          top_clips=QUICK_CLIPS, top_k=2, val_clips=QUICK_CLIPS)