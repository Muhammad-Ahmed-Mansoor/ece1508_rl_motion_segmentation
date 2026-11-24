"""
    Train a PPO or A2C agent on CEPEnv.
    python train.py --toy --vref-only --timesteps 8192
    python train.py --algo a2c --toy --vref-only --timesteps 8192
    python train.py --resolution 128x64 --timesteps 200000 --device cuda --noise
"""

import argparse
import json
from pathlib import Path

from stable_baselines3 import A2C, PPO
from stable_baselines3.common.env_util import make_vec_env

from cep_env import CEPEnv
from cep_sim import SensorConfig
from cep_rl import CEPFeatureExtractor, BitRateFlowModel, NOISY_SENSOR, load_dataset

ALGOS = {"ppo": PPO, "a2c": A2C}


def build_env(args, split="train"):
    dataset = load_dataset(args.toy, split, args.resolution, args.num_frames)
    control = ("vref",) if args.vref_only else ("exposure", "reset", "vref")
    cfg = NOISY_SENSOR if args.noise else SensorConfig()
    return CEPEnv(dataset, cfg=cfg, tile=args.tile, control=control,
                  flow_model=BitRateFlowModel(), reward_mode=args.reward_mode,
                  num_frames=args.num_frames, device=args.sim_device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, default="ppo")
    p.add_argument("--toy", action="store_true", help="use synthetic clips")
    p.add_argument("--resolution", default="128x64")
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--vref-only", action="store_true")
    p.add_argument("--noise", action="store_true", help="train with sensor noise on")
    p.add_argument("--num-frames", type=int, default=None)
    p.add_argument("--reward-mode", default="anytime")
    p.add_argument("--timesteps", type=int, default=20000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--device", default="auto", help="where the agent trains")
    p.add_argument("--sim-device", default="cpu", help="where the simulator runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="default: runs/<algo>")
    args = p.parse_args()

    out = Path(args.out or f"runs/{args.algo}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    vec_env = make_vec_env(lambda: build_env(args), n_envs=args.n_envs, seed=args.seed,
                           monitor_dir=str(out / "monitor"))
    model = ALGOS[args.algo](
        "CnnPolicy", vec_env, seed=args.seed, device=args.device, verbose=1,
        policy_kwargs=dict(features_extractor_class=CEPFeatureExtractor,
                           normalize_images=False),
        **({"n_steps": 128, "batch_size": 128} if args.algo == "ppo" else {}))
    model.learn(total_timesteps=args.timesteps)
    model.save(out / "model")
    print(f"saved {out / 'model.zip'}")


if __name__ == "__main__":
    main()
