"""Learn a 16x16 code tile jointly with a motion network trained from scratch (learned_tile.py).
Stage 3 of run_training.py, once per seed.

Recipe: the network recipe of train_network.py (240 epochs, batch 16, AdamW 1e-3, weight decay 1e-4,
3 % warmup then cosine, clipping at 1 on the network, augmentation "full"). The tile parameters
have their own AdamW group (lr 1e-2, no weight decay) with the same warmup, then cosine decay to 0
at 80 % of training; the tile is frozen (exact codes, no gradients) for the last 20 %. The initial
tile is one random draw (p 0.5, q 0.75, reachable levels).
Every 1/20 of the run the network is evaluated on the validation split with the tile's exact codes
(1 draw, all 65 steps); best.pt keeps the network and tile with the best dice_time.

Output folder: config.json, metrics.csv, val.csv, val/step<N>.json and .png, ckpt_*.pt, best.pt,
final.pt and best_tile.pt (the best network and the tile's exact codes only, the format of
checkpoints/learned_tile_seed*.pt).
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
from learned_tile import LearnedTile, simulate_straight_through, tile_stats
from losses import motion_loss
from network import MotionNet, n_params, raw_to_uvm
from runlog import Checkpointer, CsvLog, newest_checkpoint, log_line, open_run, rng_state, save_atomic, set_rng_state
from train_network import lr_factor

CSV_FIELDS = ("step", "epoch", "loss", "grad_norm", "lr", "tile_lr", "codes_learning", "elapsed_h")
VAL_FIELDS = (("step", "dice_time", "isnr65", "score", "r_rate", "e_rate", "r_flip", "e_flip", "level_changed")
              + tuple(f"level_{k}" for k in range(config.N_LEVELS)) + ("seconds",))


def tile_lr_factor(step, total_steps, warmup_frac, freeze):
    """The tile's schedule: the same warmup, then cosine to 0 at the freeze point; 0 afterwards."""
    warm = max(1, int(warmup_frac * total_steps))
    end = int((1 - freeze) * total_steps)
    if step >= end:
        return 0.0
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, end - warm)))


def make_x(tile, L, cfg, learning):
    """Sensor output for a batch: straight-through while the tile learns, exact and no-grad after."""
    h, w = L.shape[-2:]
    if learning:
        r, e, threshold, phi = tile.straight_through(cfg.tile_temp)
        return simulate_straight_through(L, sensor.repeat_tile(r, h, w), sensor.repeat_tile(e, h, w),
                                         sensor.repeat_tile(threshold, h, w), sensor.repeat_tile(phi, h, w),
                                         cfg.tile_s)
    r, e, level = tile.hard()
    R, E, threshold = codes.full_frame(r, e, level, h, w)
    return sensor.simulate(L, R, E, threshold)


def train(cfg, run_dir):
    """Train network and tile, validate and checkpoint into run_dir; continue from the newest
    checkpoint if there is one. Returns the path of best_tile.pt."""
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
    tile = LearnedTile().to(device)
    tile.init_random_draw(cfg.seed, cfg.tile_p, cfg.tile_q)
    opt = torch.optim.AdamW([{"params": list(model.parameters())},
                             {"params": list(tile.parameters()), "lr": cfg.tile_lr, "weight_decay": 0.0}],
                            lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    steps_per_epoch = math.ceil(len(train_clips) / cfg.batch)
    total_steps = cfg.steps or math.ceil(cfg.epochs * len(train_clips) / cfg.batch)
    freeze_step = int((1 - cfg.tile_freeze) * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [
        lambda s: lr_factor(s, total_steps, cfg.warmup_frac),
        lambda s: tile_lr_factor(s, total_steps, cfg.warmup_frac, cfg.tile_freeze)])

    step = 0
    elapsed = 0.0
    best = -float("inf")                                   # best validation dice_time
    ckpt = newest_checkpoint(run_dir)
    if ckpt is not None:
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["network"])
        tile.load_state_dict(state["tile"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        set_rng_state(state["rng"], {"gen": gen})
        step, elapsed, best = state["step"], state["elapsed"], state["best"]
        log_line(f"resumed from {ckpt} at step {step}")
    if cfg.compile:
        model.trunk = torch.compile(model.trunk)
    log_line(f"MotionNet {n_params(model):,} parameters; {total_steps} steps x batch {cfg.batch}, "
             f"the tile learns until step {freeze_step}")

    csv_log = CsvLog(run_dir / "metrics.csv", CSV_FIELDS)
    val_log = CsvLog(run_dir / "val.csv", VAL_FIELDS)
    checkpointer = Checkpointer(run_dir, cfg.checkpoint_minutes, cfg.keep_checkpoints)
    val_every = max(1, total_steps // cfg.n_val)
    network_params = list(model.parameters())

    def state_dict():
        """Everything needed to resume."""
        return {"network": model.state_dict(), "tile": tile.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "rng": rng_state({"gen": gen}), "step": step, "elapsed": elapsed,
                "best": best, "config": dataclasses.asdict(cfg)}

    model.train()
    t_last = time.time()
    while step < total_steps:
        learning = step < freeze_step
        idx = sample_indices(weights, cfg.batch, gen)
        frames, labels = augment_batch(train_clips.frames[idx], train_clips.labels[idx], gen, cfg.augment)
        x = make_x(tile, linearize(frames, lut), cfg, learning)       # (B, T, 4, H, W)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
            raw, t0, sample = model.train_forward(x, cfg.k_train, gen)
        pred = raw_to_uvm(raw)
        target = labels[sample] / config.TARGET_SCALE
        loss, _, _ = motion_loss(pred, target, t0, cfg.uv_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(network_params, cfg.grad_clip)   # the network only
        opt.step()
        if learning:
            tile.clamp_()
        sched.step()
        step += 1
        now = time.time()
        elapsed += now - t_last
        t_last = now
        lrs = sched.get_last_lr()
        csv_log.write({"step": step, "epoch": step / steps_per_epoch, "loss": loss.item(), "grad_norm": grad_norm.item(),
                       "lr": lrs[0], "tile_lr": lrs[1], "codes_learning": int(learning), "elapsed_h": elapsed / 3600})
        if step % 50 == 0:
            log_line(f"step {step}/{total_steps} loss {loss.item():.4f} tile lr {lrs[1]:.2e}"
                     f"{'' if learning else ' (tile frozen)'}")
        if step % val_every == 0 or step == total_steps:
            t_val = time.time()
            model.eval()
            r, e, level = tile.hard()
            res, example = evaluate_codes(model, val_clips, codes.fixed_tile_code_fn(r, e, level), 1, cfg.bf16)
            model.train()
            write_result(res, example, run_dir / "val", f"step{step:06d}", f"step {step}, learned tile")
            row = {"step": step, "dice_time": res["dice_time"], "isnr65": res["isnr65"], "score": res["score"],
                   "seconds": time.time() - t_val}
            row.update(tile_stats(tile))
            val_log.write(row)
            if res["dice_time"] > best:
                best = res["dice_time"]
                save_atomic(state_dict(), run_dir / "best.pt")
                save_atomic({"network": model.state_dict(), "reset": r, "expose": e, "level": level},
                            run_dir / "best_tile.pt")
            log_line(f"VAL step {step}: dice_time {res['dice_time']:.4f} ISNR65 {res['isnr65']:.2f} (best {best:.4f})")
            t_last = time.time()
        if checkpointer.due() or step == total_steps:
            path = checkpointer.save(state_dict(), step)
            log_line(f"checkpoint {path.name}")
            t_last = time.time()
    save_atomic(state_dict(), run_dir / "final.pt")
    log_line(f"done: {step} steps, {elapsed / 3600:.2f} h, best validation dice_time {best:.4f}")
    return run_dir / "best_tile.pt"
