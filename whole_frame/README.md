# Whole-frame code selection with PPO and A2C

## Background

A coded-exposure sensor splits one exposure into 65 sub-exposures. At each one, every pixel can be
reset, exposed or not, and compared against a threshold, giving one bit per pixel. Here the codes are
the same for the whole frame: at every sub-exposure the agent picks a reset probability, an exposure
probability and a threshold. A frozen ConvGRU motion estimator reads the bits and predicts the motion
map. The reward is the improvement over a fixed middle setting (reset 0.25, exposure 0.75,
threshold 0.5). We compare PPO and A2C against random codes and fixed code settings, with a clean
and a noisy sensor.

## Files

| File | What it does |
|---|---|
| `cep_env.py` | Gymnasium environment: one episode is one clip, one step is one sub-exposure |
| `cep_rl.py` | Feature extractor, baselines, noise levels and the evaluation loop |
| `estimator.py` | Loads the motion estimator and the dataset |
| `cep_sim.py` | Standalone per-pixel sensor model with noise |
| `train.py` | Trains a PPO or A2C agent |
| `evaluate.py` | Compares baselines and trained agents on a clean and a noisy sensor |
| `sweep.py` | Changes one fixed code statistic at a time and compares with random codes |
| `noise_eval.py` | Robustness to sensor noise, with an optional grid of fixed codes |
| `plot_summary.py`, `plot_training.py`, `plot_policy.py` | Summary plots, training curves and what a trained agent chooses |
| `test_*.py` | Tests |

## Results

| Folder | Contents |
|---|---|
| `results/ppo_main_s*`, `results/a2c_main_s*` | Main PPO and A2C runs, 3 seeds each: model, arguments and training logs |
| `results/eval_val_full/` | Every method on the full validation split, one JSON each |
| `results/figures/` | Summary plots and `summary.csv` with all numbers |
| `results/sweep_val100/` | One-statistic-at-a-time sweep of fixed codes |
| `results/noise/` | Trained agents and fixed codes at noise levels 0, 1, 4 and 16 (level k means k times less light; 0 is a clean sensor) |
| `results/noise_n16/`, `results/noise_mix/`, `results/noise_long/` | PPO trained at noise level 16, with a random noise level per episode, and for 600k steps |

In short, on the validation split and measured by ISNR at the last sub-exposure, PPO consistently
improved over the middle setting and random codes across all three seeds (7.18 ± 0.05 dB, against
7.07 and 6.86 dB), while A2C was less stable (6.63 ± 0.85 dB). A well-chosen fixed code remained a
strong baseline: the best one from a grid search on the validation split reached 7.60 dB. Training
under strong noise, with a random noise level per episode, or for three times as many steps did not
change this picture. All numbers are in `results/figures/summary.csv`.
