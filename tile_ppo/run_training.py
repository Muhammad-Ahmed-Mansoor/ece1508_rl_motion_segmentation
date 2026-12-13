"""Train everything from scratch, in order, into an output folder (default outputs/):

  1. network  the motion network on random codes (train_network.py)          -> <out>/network/
  2. sweep    the best fixed statistics, with that network (fixed_sweep.py)   -> <out>/fixed_sweep/
  3. tiles    a learned tile and its network, per seed (train_learned_tile.py) -> <out>/learned_tile_seedK/
  4. ppo      PPO with each reward, per seed, starting from the network of
              stage 1 (train_ppo.py)                                          -> <out>/ppo_<reward>_seedK/

Every stage writes its config, checkpoints and training logs (CSV) to its own folder. A stage whose
folder already holds its final file is skipped, and an interrupted stage continues from its newest
checkpoint, so the same command can simply be run again. The provided checkpoints in checkpoints/
are never written. Dataset preparation is separate (prepare_dataset.py).

Usage:
  python run_training.py                                  (everything: about 32 GPU hours)
  python run_training.py --stages tiles --seeds 1 --gpu 2
  python run_training.py --quick                          (a short run of every stage, into outputs/quick/)
  python run_training.py --data /path/to/processed/dataset
"""

import argparse
from pathlib import Path

import torch

import config
import fixed_sweep
import train_learned_tile
import train_network
import train_ppo
from config import LearnedTileConfig, NetworkConfig, PPOConfig, SweepConfig
from runlog import log_line


def network_config(quick):
    """The motion network's training settings (short ones with --quick)."""
    if quick:
        return NetworkConfig(steps=config.QUICK_STEPS, max_clips=config.QUICK_CLIPS,
                             n_val=config.QUICK_VALIDATIONS, compile=False)
    return NetworkConfig()


def tile_config(seed, quick):
    """A learned tile's training settings (short ones with --quick)."""
    if quick:
        return LearnedTileConfig(seed=seed, steps=config.QUICK_STEPS, max_clips=config.QUICK_CLIPS,
                                 n_val=config.QUICK_VALIDATIONS, compile=False)
    return LearnedTileConfig(seed=seed)


def ppo_config(reward, seed, network_path, quick):
    """A PPO run's settings (short ones with --quick), starting from the network at network_path."""
    if quick:
        return PPOConfig(seed=seed, reward=reward, init_network=str(network_path),
                         max_hours=config.QUICK_PPO_HOURS, max_clips=config.QUICK_CLIPS)
    return PPOConfig(seed=seed, reward=reward, init_network=str(network_path))


def is_done(stage_dir, final_file):
    """True (and a message) if the stage's folder already holds its final file."""
    if (stage_dir / final_file).exists():
        log_line(f"skip {stage_dir.name}: {final_file} exists")
        return True
    return False


def main():
    """Run the chosen stages in order."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", choices=config.STAGES, default=list(config.STAGES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    ap.add_argument("--gpu", type=int, default=0, help="index of the GPU to use")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default outputs/, or outputs/quick/)")
    ap.add_argument("--quick", action="store_true", help="a short run of every stage, to check the pipeline")
    ap.add_argument("--data", type=Path, default=config.PROCESSED_DIR, help="the processed dataset folder")
    args = ap.parse_args()
    config.PROCESSED_DIR = args.data        # every module reads the dataset location from config
    out = args.out
    if out is None:
        out = config.OUTPUTS_DIR / "quick" if args.quick else config.OUTPUTS_DIR
    out = out.resolve()
    torch.cuda.set_device(args.gpu)
    network_path = out / "network" / "best_network.pt"

    if "network" in args.stages:
        stage_dir = out / "network"
        if not is_done(stage_dir, "final.pt"):
            log_line("stage 1: motion network on random codes")
            train_network.train(network_config(args.quick), stage_dir)

    if "sweep" in args.stages:
        stage_dir = out / "fixed_sweep"
        if not is_done(stage_dir, "winner.json"):
            if not network_path.exists():
                raise SystemExit(f"{network_path} is missing: run the network stage first")
            log_line("stage 2: best fixed statistics")
            sweep_cfg = config.QUICK_SWEEP if args.quick else SweepConfig()
            fixed_sweep.run_sweep(network_path, sweep_cfg, stage_dir)

    if "tiles" in args.stages:
        for seed in args.seeds:
            stage_dir = out / f"learned_tile_seed{seed}"
            if not is_done(stage_dir, "final.pt"):
                log_line(f"stage 3: learned tile, seed {seed}")
                train_learned_tile.train(tile_config(seed, args.quick), stage_dir)

    if "ppo" in args.stages:
        if not network_path.exists():
            raise SystemExit(f"{network_path} is missing: run the network stage first")
        for reward in config.REWARDS:
            for seed in args.seeds:
                stage_dir = out / f"ppo_{reward}_seed{seed}"
                if not is_done(stage_dir, "final.pt"):
                    log_line(f"stage 4: PPO, reward {reward}, seed {seed}")
                    train_ppo.train(ppo_config(reward, seed, network_path, args.quick), stage_dir)
    log_line(f"all chosen stages done; outputs in {out}")


if __name__ == "__main__":
    main()
