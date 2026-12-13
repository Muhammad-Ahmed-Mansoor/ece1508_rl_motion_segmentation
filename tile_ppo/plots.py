"""Figures. This is the only module that imports matplotlib; every function writes one PNG."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MAG_VMAX = 2.0          # px/frame, colour range of magnitude maps
DPI = 120


def magnitude_figure(true_mag, pred_mags, steps, path, title):
    """The true magnitude map and the predictions at the given 1-based steps (numpy (H, W) arrays)."""
    n = 1 + len(pred_mags)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 2.2))
    axes[0].imshow(true_mag, vmin=0, vmax=MAG_VMAX, cmap="magma")
    axes[0].set_title("true magnitude")
    for i, (pred, t) in enumerate(zip(pred_mags, steps)):
        axes[i + 1].imshow(pred, vmin=0, vmax=MAG_VMAX, cmap="magma")
        axes[i + 1].set_title(f"predicted, t = {t}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def anytime_figure(curves, path, title):
    """Soft Dice score against step t = 1..65. curves: list of (label, values list of 65)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, values in curves:
        steps = list(range(1, len(values) + 1))
        ax.plot(steps, values, label=label)
    ax.set_xlabel("step t")
    ax.set_ylabel("soft Dice score (macro over scenes)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
