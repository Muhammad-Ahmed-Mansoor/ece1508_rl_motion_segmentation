"""
    Train a PPO or A2C agent on CEPEnv.
    python train.py --toy --timesteps 4096
    python train.py --timesteps 200000 --device cuda --env-device cuda
    python train.py --algo a2c --control threshold --noise
    python train.py --tile 0 --relative --noise-level 4
    python train.py --tile 0 --relative --noise-level 1 4 16
"""

import argparse
import json
from pathlib import Path

from stable_baselines3 import A2C, PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from cep_env import CEPEnv
from cep_rl import CEPFeatureExtractor, load_dataset, noise_level
from estimator import A1_CKPT, DEFAULT_PKG, A1Estimator

ALGOS = {"ppo": PPO, "a2c": A2C}
CONTROLS = {"all": ("reset", "exposure", "threshold"), "threshold": ("threshold",)}


def build_env(args, split="train", noise=None):
    dataset = load_dataset(args.toy, split, args.pkg)
    estimator = A1Estimator(args.pkg, args.ckpt, args.env_device)
    return CEPEnv(dataset, estimator, tile=args.tile, control=CONTROLS[args.control],
                  reward_mode=args.reward_mode, relative=getattr(args, "relative", False),
                  noise=noise, num_frames=args.num_frames,
                  device=args.env_device, pkg=args.pkg)


def load_settings(model_path):
    """Environment settings saved next to a trained model (its args.json)."""
    path = Path(model_path).parent / "args.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def apply_settings(args, model_paths, keys=("tile", "control")):
    """Use the tile size and control a model was trained with."""
    for model_path in filter(None, model_paths):
        for key, value in load_settings(model_path).items():
            if key in keys and getattr(args, key) != value:
                print(f"using {key}={value} from {model_path}")
                setattr(args, key, value)


def add_env_args(p):
    p.add_argument("--pkg", default=DEFAULT_PKG, help="path to the estimator package")
    p.add_argument("--ckpt", default=A1_CKPT, help="estimator checkpoint, relative to --pkg")
    p.add_argument("--toy", action="store_true", help="use synthetic clips")
    p.add_argument("--tile", type=int, default=16, help="0 = one setting for the whole frame")
    p.add_argument("--control", choices=CONTROLS, default="all")
    p.add_argument("--num-frames", type=int, default=None)
    p.add_argument("--reward-mode", default="anytime")
    p.add_argument("--relative", action="store_true",
                   help="reward = improvement over the middle policy on the same clip")
    p.add_argument("--env-device", default="cpu", help="where the sensor and estimator run")


def main():
    p = argparse.ArgumentParser()
    add_env_args(p)
    p.add_argument("--algo", choices=ALGOS, default="ppo")
    p.add_argument("--noise", action="store_true", help="train with sensor noise on (level 1)")
    p.add_argument("--noise-level", type=float, nargs="+", default=[0.0],
                   help="k times less light; 0 = clean; several values = one drawn per episode")
    p.add_argument("--timesteps", type=int, default=20000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--device", default="auto", help="where the agent trains")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="default: runs/<algo>")
    args = p.parse_args()

    out = Path(args.out or f"runs/{args.algo}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    if len(args.noise_level) == 1:
        noise = noise_level(args.noise_level[0] or float(args.noise))
    else:
        noise = [noise_level(k) for k in args.noise_level]
    vec_env = make_vec_env(lambda: build_env(args, noise=noise), n_envs=args.n_envs,
                           seed=args.seed, monitor_dir=str(out / "monitor"))
    ppo_kwargs = dict(n_steps=130, batch_size=130, n_epochs=5, learning_rate=1e-4, target_kl=0.03)
    model = ALGOS[args.algo](
        "CnnPolicy", vec_env, seed=args.seed, device=args.device, verbose=1,
        policy_kwargs=dict(features_extractor_class=CEPFeatureExtractor,
                           normalize_images=False, log_std_init=-1.0),
        **(ppo_kwargs if args.algo == "ppo" else {}))
    checkpoints = CheckpointCallback(save_freq=max(50000 // args.n_envs, 1),
                                     save_path=str(out / "checkpoints"))
    model.learn(total_timesteps=args.timesteps, callback=checkpoints)
    model.save(out / "model")
    print(f"saved {out / 'model.zip'}")


if __name__ == "__main__":
    main()