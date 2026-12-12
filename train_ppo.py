"""Train a PPO code policy (stable-baselines3) with a co-trained motion network. Stage 4 of
run_training.py, once per reward and seed.

The policy starts from random codes (ppo_policy.CodePolicy: P(R) 0.5, P(E) 0.75, uniform levels) and
the network from the random-codes network (PPOConfig.init_network). The algorithm is
stable-baselines3's PPO, unchanged (n_steps 65, batch 260, 4 epochs, lr 1e-4, clip 0.2, gamma 1, lambda 0.95, no
entropy bonus, value coefficient 0.5, gradient norm 0.5, normalized advantages, target_kl 0.0293).
The callback adds:
  - co-training: at the end of every rollout, one AdamW step (lr 1e-4) of the network on the
    rollout's own 16 code histories with the training loss (ppo_env.CodeEnv.cotrain_step);
  - evaluation every 15 minutes, at the start and at the end: the full validation split, all 65
    steps, the current policy (sampled, 2 draws) and network;
  - a checkpoint every 20 minutes and the time limit.

Output folder: config.json; progress.csv (stable-baselines3's per-iteration log, including
train/approx_kl, train/clip_fraction, train/entropy_loss, train/n_updates and the rollout
statistics under episode/; a resumed run writes progress_resume_<time>.csv); eval.csv;
eval/iter<N>.json and .png; ckpt_*.pt; final.pt (everything) and final_policy.pt (policy and
network only, the format of checkpoints/ppo_*.pt).
"""

import dataclasses
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import CSVOutputFormat, Logger

import config
from dataset import ClipSet, linear_lut
from evaluate import evaluate_policy, write_result
from network import load_network, set_tf32
from ppo_env import ClosedLoop, CodeEnv
from ppo_policy import CodePolicy
from runlog import Checkpointer, CsvLog, newest_checkpoint, log_line, open_run, rng_state, save_atomic, set_rng_state

TOTAL_TIMESTEPS = 10 ** 12           # never reached: the callback stops training at the time limit
EVAL_METRICS = ("dice_time", "isnr65", "score", "score65", "isnr", "dice_t16_tau0.1", "dice_t16_tau0.4",
                "dice_t16_tau1.6", "dice_t32_tau0.1", "dice_t32_tau0.4", "dice_t32_tau1.6", "dice_t65_tau0.1",
                "dice_t65_tau0.4", "dice_t65_tau1.6")
CODE_KEYS = ("reset_rate", "exposure_rate", "mean_level", "unreachable_rate", "pos_std_reset", "pos_std_exposure",
             "pos_std_level", "step_std_reset", "step_std_exposure", "step_std_level")
EVAL_FIELDS = ("iteration", "elapsed_h", "timesteps") + EVAL_METRICS + CODE_KEYS + ("eval_seconds",)
EPISODE_KEYS = ("reward_return", "dice_return", "mse_return", "unreachable_rate", "final_score", "reset_rate",
                "exposure_rate", "mean_level")
EVAL_MARGIN_HOURS = 0.05             # stop training this long before max_hours, for the final evaluation


class TrainingCallback(BaseCallback):
    """Co-training at the end of every rollout, evaluation, checkpoints and the time limit."""

    def __init__(self, run):
        """run: the Run object that owns the network, the environment and the logs."""
        super().__init__()
        self.run = run

    def _on_training_start(self):
        """Evaluate the untrained policy (not again when resuming)."""
        if self.run.iteration == 0:
            self.run.evaluate()

    def _on_step(self):
        """Returning False stops stable-baselines3's training loop."""
        return not self.run.time_up()

    def _on_rollout_end(self):
        """Co-train the network, log the episode, evaluate and checkpoint when due."""
        run = self.run
        ep = run.env.last_episode
        loss, grad_norm = run.env.cotrain_step()
        # The next rollout starts from an observation computed with the old network; recompute it.
        self.model._last_obs = run.env.current_obs()
        run.iteration += 1
        for key in EPISODE_KEYS:
            self.logger.record(f"episode/{key}", ep[key])
        self.logger.record("episode/motion_loss", loss)
        self.logger.record("episode/motion_grad_norm", grad_norm)
        self.logger.record("episode/iteration", run.iteration)
        self.logger.record("episode/elapsed_h", run.elapsed_h())
        if run.iteration % 10 == 0:
            approx_kl = self.logger.name_to_value.get("train/approx_kl", float("nan"))
            log_line(f"iter {run.iteration}: reward_return {ep['reward_return']:.5f} dice_return "
                         f"{ep['dice_return']:.4f} mse_return {ep['mse_return']:.5f} unreachable "
                         f"{ep['unreachable_rate']:.3f} motion_loss {loss:.4f} approx_kl {approx_kl:.4f}")
        if time.time() - run.last_eval >= run.cfg.eval_every_minutes * 60:
            run.evaluate()
        if run.checkpointer.due():
            run.save_checkpoint()


class Run:
    """Everything of one training run: data, network, environment, PPO, logs."""

    def __init__(self, cfg, run_dir, resume_state):
        """Build the run; resume_state is a checkpoint dict or None."""
        self.cfg = cfg
        self.run_dir = run_dir
        self.device = torch.device("cuda")
        self.train = ClipSet("train", self.device, max_clips=cfg.max_clips)
        self.val = ClipSet("val", self.device, max_clips=cfg.max_clips)
        lut = linear_lut(self.device)
        self.model = load_network(config.PROJECT_DIR / cfg.init_network, self.device)
        self.net_opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.net_lr, weight_decay=cfg.net_weight_decay)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(cfg.seed)
        self.env = CodeEnv(self.model, self.net_opt, self.train, lut, cfg, self.gen)
        self.eval_loop = ClosedLoop(self.model, lut, cfg.bf16)
        self.ppo = PPO(CodePolicy, self.env, n_steps=cfg.n_steps, batch_size=cfg.batch_size, n_epochs=cfg.n_epochs,
                       learning_rate=cfg.learning_rate, clip_range=cfg.clip_range, gamma=cfg.gamma,
                       gae_lambda=cfg.gae_lambda, ent_coef=cfg.ent_coef, vf_coef=cfg.vf_coef,
                       max_grad_norm=cfg.max_grad_norm, normalize_advantage=True, target_kl=cfg.target_kl,
                       policy_kwargs={"hidden": cfg.hidden, "critic_hidden": cfg.critic_hidden},
                       seed=cfg.seed, device=self.device, verbose=0)
        # stable-baselines3 opens its CSV in write mode, so a resumed run logs to a new file instead of overwriting.
        csv_name = "progress.csv" if resume_state is None else f"progress_resume_{time.strftime('%H%M%S')}.csv"
        self.ppo.set_logger(Logger(str(run_dir), [CSVOutputFormat(str(run_dir / csv_name))]))
        self.iteration = 0
        self.hours_before = 0.0
        if resume_state is not None:
            self.load_state(resume_state)
        self.t_start = time.time()
        self.last_eval = time.time()
        self.checkpointer = Checkpointer(run_dir, cfg.checkpoint_minutes, cfg.keep_checkpoints)
        self.eval_log = CsvLog(run_dir / "eval.csv", EVAL_FIELDS)

    def elapsed_h(self):
        """Training hours so far, including earlier legs of a resumed run."""
        return self.hours_before + (time.time() - self.t_start) / 3600

    def time_up(self):
        """True once the time limit (minus the margin for the final evaluation) is reached."""
        return self.elapsed_h() >= self.cfg.max_hours - EVAL_MARGIN_HOURS

    def evaluate(self):
        """Evaluation of the sampled policy on the validation split; one eval.csv row, JSON and figure."""
        t0 = time.time()
        policy = self.ppo.policy
        policy.set_training_mode(False)
        res, example = evaluate_policy(policy, self.eval_loop, self.val)
        write_result(res, example, self.run_dir / "eval", f"iter{self.iteration:06d}", f"iteration {self.iteration}, PPO")
        row = {"iteration": self.iteration, "elapsed_h": self.elapsed_h(), "timesteps": self.ppo.num_timesteps}
        for key in EVAL_METRICS + CODE_KEYS:
            row[key] = res[key]
        row["eval_seconds"] = time.time() - t0
        self.eval_log.write(row)
        log_line(f"EVAL iter {self.iteration}: dice_time {row['dice_time']:.4f} ISNR65 {row['isnr65']:.2f} "
                 f"unreachable {row['unreachable_rate']:.3f}; {row['eval_seconds']:.0f}s")
        self.last_eval = time.time()

    def state(self):
        """Everything needed to resume."""
        return {"policy": self.ppo.policy.state_dict(), "policy_opt": self.ppo.policy.optimizer.state_dict(),
                "network": self.model.state_dict(), "net_opt": self.net_opt.state_dict(),
                "num_timesteps": self.ppo.num_timesteps, "iteration": self.iteration, "elapsed_h": self.elapsed_h(),
                "rng": rng_state({"env": self.gen}), "config": dataclasses.asdict(self.cfg)}

    def inference_state(self):
        """Policy and network only: the format of checkpoints/ppo_*.pt (evaluate.load_ppo)."""
        return {"policy": self.ppo.policy.state_dict(), "network": self.model.state_dict(),
                "hidden": self.cfg.hidden, "critic_hidden": self.cfg.critic_hidden, "reward": self.cfg.reward,
                "seed": self.cfg.seed, "iterations": self.iteration}

    def load_state(self, st):
        """Restore a checkpoint dict."""
        self.ppo.policy.load_state_dict(st["policy"])
        self.ppo.policy.optimizer.load_state_dict(st["policy_opt"])
        self.model.load_state_dict(st["network"])
        self.net_opt.load_state_dict(st["net_opt"])
        self.ppo.num_timesteps = st["num_timesteps"]
        self.iteration = st["iteration"]
        self.hours_before = st["elapsed_h"]
        set_rng_state(st["rng"], {"env": self.gen})

    def save_checkpoint(self):
        """A periodic checkpoint."""
        path = self.checkpointer.save(self.state(), self.iteration)
        log_line(f"checkpoint {path.name}")

    def learn(self):
        """stable-baselines3's training loop with the callback, until the time limit."""
        self.ppo.learn(TOTAL_TIMESTEPS, callback=TrainingCallback(self), log_interval=1, reset_num_timesteps=False)


def train(cfg, run_dir):
    """Train into run_dir, continuing from the newest checkpoint if there is one; final evaluation and
    checkpoints. Returns the path of final_policy.pt."""
    if cfg.reward not in config.REWARDS:
        raise ValueError(f"reward must be one of {config.REWARDS}")
    cfg = open_run(run_dir, cfg)
    set_tf32(False)
    torch.backends.cudnn.benchmark = False      # an earlier stage in the same process may have turned it on
    resume_state = None
    ckpt = newest_checkpoint(run_dir)
    if ckpt is not None:
        resume_state = torch.load(ckpt, map_location="cuda", weights_only=False)
        log_line(f"resuming from {ckpt}")
    torch.manual_seed(cfg.seed)
    run = Run(cfg, run_dir, resume_state)
    log_line(f"PPO: {len(run.train)} training clips, {len(run.val)} validation clips; "
             f"reward {cfg.reward}; target_kl {cfg.target_kl}; max_hours {cfg.max_hours}")
    run.learn()
    run.evaluate()
    save_atomic(run.state(), run_dir / "final.pt")
    save_atomic(run.inference_state(), run_dir / "final_policy.pt")
    log_line(f"done: {run.iteration} iterations, {run.elapsed_h():.2f} h")
    return run_dir / "final_policy.pt"
