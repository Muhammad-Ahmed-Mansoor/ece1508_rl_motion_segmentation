"""Train the motion network from scratch on random codes (codes.random_codes). Stage 1 of run_training.py.

Recipe: 240 epochs of the training split at batch 16, AdamW (lr 1e-3, weight decay 1e-4), 3 % linear
warmup then cosine decay, gradient clipping at 1, the loss at 4 random steps per clip, augmentation
"full" (flips, time reversal, 10 % static clips), bf16 autocast, the trunk compiled. Every 1/20 of
the run the network is evaluated on the validation split with seeded random codes (2 draws, all 65
steps); best.pt keeps the network with the best dice_time.

Output folder: config.json, metrics.csv (every step), val.csv, val/step<N>.json and .png,
ckpt_*.pt (every 20 min), best.pt, final.pt, and best_network.pt (the best network's weights only,
the format of checkpoints/random_codes_network.pt).
"""

import dataclasses
import math
import time

import torch

import codes
import config
import sensor
from augment import augment_batch
from dataset import ClipSet, linear_lut, linearize, sample_indices, scene_balanced_weights
from evaluate import evaluate_codes, write_result
from losses import supervised_step
from network import MotionNet, n_params
from runlog import Checkpointer, CsvLog, newest_checkpoint, log_line, open_run, rng_state, save_atomic, set_rng_state

CSV_FIELDS = ("step", "epoch", "loss", "grad_norm", "lr", "elapsed_h")
VAL_FIELDS = ("step", "dice_time", "isnr65", "score", "seconds")


def lr_factor(step, total_steps, warmup_frac):
    """Linear warmup, then cosine decay to 0."""
    warm = max(1, int(warmup_frac * total_steps))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, total_steps - warm)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def make_batch(train_clips, weights, cfg, lut, gen):
    """Random codes on a scene-balanced, augmented batch -> x (B, T, 4, H, W), labels (B, 3, H, W)."""
    idx = sample_indices(weights, cfg.batch, gen)
    frames, labels = augment_batch(train_clips.frames[idx], train_clips.labels[idx], gen, cfg.augment)
    R, E, threshold = codes.random_codes(cfg.batch, gen, train_clips.device, shape=frames.shape[1:])
    return sensor.simulate(linearize(frames, lut), R, E, threshold), labels


def train(cfg, run_dir):
    """Train, validate and checkpoint into run_dir; continue from the newest checkpoint if there is
    one. Returns the path of best_network.pt."""
    cfg = open_run(run_dir, cfg)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_clips = ClipSet("train", device, max_clips=cfg.max_clips)
    val_clips = ClipSet("val", device, max_clips=cfg.max_clips)
    log_line(f"data: {len(train_clips)} training clips ({train_clips.n_excluded} excluded), "
             f"{len(val_clips)} validation clips")
    weights = scene_balanced_weights(train_clips.group_idx)
    lut = linear_lut(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    model = MotionNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    steps_per_epoch = math.ceil(len(train_clips) / cfg.batch)
    total_steps = cfg.steps or math.ceil(cfg.epochs * len(train_clips) / cfg.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps, cfg.warmup_frac))

    step = 0
    elapsed = 0.0
    best = -float("inf")                                   # best validation dice_time
    ckpt = newest_checkpoint(run_dir)
    if ckpt is not None:
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["network"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        set_rng_state(state["rng"], {"gen": gen})
        step, elapsed, best = state["step"], state["elapsed"], state["best"]
        log_line(f"resumed from {ckpt} at step {step}")
    if cfg.compile:
        model.trunk = torch.compile(model.trunk)           # the state_dict keys stay the same
    log_line(f"MotionNet: {n_params(model):,} parameters, {total_steps} steps x batch {cfg.batch}")

    csv_log = CsvLog(run_dir / "metrics.csv", CSV_FIELDS)
    val_log = CsvLog(run_dir / "val.csv", VAL_FIELDS)
    checkpointer = Checkpointer(run_dir, cfg.checkpoint_minutes, cfg.keep_checkpoints)
    val_every = max(1, total_steps // cfg.n_val)

    def state_dict():
        """Everything needed to resume."""
        return {"network": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "rng": rng_state({"gen": gen}), "step": step, "elapsed": elapsed, "best": best,
                "config": dataclasses.asdict(cfg)}

    model.train()
    t_last = time.time()
    while step < total_steps:
        x, labels = make_batch(train_clips, weights, cfg, lut, gen)
        loss, grad_norm = supervised_step(model, opt, x, labels, cfg.k_train, cfg.uv_weight, cfg.grad_clip,
                                          cfg.bf16, gen)
        sched.step()
        step += 1
        now = time.time()
        elapsed += now - t_last
        t_last = now
        csv_log.write({"step": step, "epoch": step / steps_per_epoch, "loss": loss.item(),
                       "grad_norm": grad_norm.item(), "lr": sched.get_last_lr()[0], "elapsed_h": elapsed / 3600})
        if step % 50 == 0:
            log_line(f"step {step}/{total_steps} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e}")
        if step % val_every == 0 or step == total_steps:
            t_val = time.time()
            model.eval()
            res, example = evaluate_codes(model, val_clips, codes.seeded_random_codes, config.EVAL_DRAWS, cfg.bf16)
            model.train()
            write_result(res, example, run_dir / "val", f"step{step:06d}", f"step {step}, random codes")
            val_log.write({"step": step, "dice_time": res["dice_time"], "isnr65": res["isnr65"],
                           "score": res["score"], "seconds": time.time() - t_val})
            if res["dice_time"] > best:
                best = res["dice_time"]
                save_atomic(state_dict(), run_dir / "best.pt")
                save_atomic({"network": model.state_dict()}, run_dir / "best_network.pt")
            log_line(f"VAL step {step}: dice_time {res['dice_time']:.4f} ISNR65 {res['isnr65']:.2f} (best {best:.4f})")
            t_last = time.time()
        if checkpointer.due() or step == total_steps:
            path = checkpointer.save(state_dict(), step)
            log_line(f"checkpoint {path.name}")
            t_last = time.time()
    save_atomic(state_dict(), run_dir / "final.pt")
    log_line(f"done: {step} steps, {elapsed / 3600:.2f} h, best validation dice_time {best:.4f}")
    return run_dir / "best_network.pt"
