from dataclasses import dataclass
import numpy as np

@dataclass
class SensorConfig:
    """All sensor parameters in one place.

    Every default is a PLACEHOLDER until we get real numbers from the lab.
    Charge is measured in electrons. All noise is off by default.
    """
    # Electrons collected in one subexposure at intensity 1.0
    electrons_per_step: float = 500.0
    # Full-well capacity: charge cannot go above this
    full_well: float = 8000.0
    # Photon noise: collected electrons follow a Poisson distribution
    shot_noise: bool = False
    # Comparator read noise: new random error at every comparison
    read_noise_std: float = 0.0
    # Fixed per-pixel comparator offset
    offset_std: float = 0.0
    # Which "chip" we have: same offset_seed = same fixed offsets in every frame
    offset_seed: int = 0


def one_pixel(intensities, exposure, reset, vref, cfg):
    """Simulate one pixel over several subexposures (noise-free reference).

    intensities: light intensity at each step (0 to 1)
    exposure:    1 = collect light this step, 0 = don't
    reset:       1 = clear the charge at the start of this step
    vref:        normalized threshold at each step (0 to 1, 1 = full well)
    cfg:         SensorConfig
    returns:     list of bits, 1 if charge > threshold at that step
    """
    charge = 0
    bits = []
    for t in range(len(intensities)):
        # 1. Reset: clear charge first
        if reset[t]:
            charge = 0
        # 2. Expose: collect charge, but never above the full well
        if exposure[t]:
            charge += intensities[t] * cfg.electrons_per_step
            charge = min(charge, cfg.full_well)
        # 3. Compare: happens every step, exposed or not
        threshold = vref[t] * cfg.full_well
        bits.append(1 if charge > threshold else 0)
    return bits


def chip_offset(cfg, H, W):
    """Fixed per-pixel comparator offset for this chip, shape (H, W)."""
    if cfg.offset_std > 0:
        chip_rng = np.random.default_rng(cfg.offset_seed)
        return chip_rng.normal(0.0, cfg.offset_std, (H, W))
    return np.zeros((H, W))


def sensor_step(charge, frame, exposure, reset, vref, cfg, offset, rng):
    """Advance the sensor by ONE subexposure.

    charge:   (H, W) charge before this step
    frame:    (H, W) light intensity for this step
    exposure, reset, vref: (H, W) codes for this step
    offset:   (H, W) from chip_offset
    rng:      numpy random generator for shot and read noise
    returns:  (new charge (H, W), bits (H, W))
    """
    # 1. Reset: where reset is 1, charge becomes 0; elsewhere unchanged
    charge = np.where(reset == 1, 0.0, charge)
    # 2. Expose: where exposure is 1, add light; then clip at the full well
    collected = frame * cfg.electrons_per_step
    if cfg.shot_noise:
        collected = rng.poisson(collected)
    charge = np.where(exposure == 1, charge + collected, charge)
    charge = np.minimum(charge, cfg.full_well)
    # 3. Compare: true charge plus offset and read noise, against the threshold
    measured = charge + offset
    if cfg.read_noise_std > 0:
        measured = measured + rng.normal(0.0, cfg.read_noise_std, charge.shape)
    bits = (measured > vref * cfg.full_well).astype(np.uint8)
    return charge, bits


def simulate(video, exposure, reset, vref, cfg, seed=None):
    """Simulate every pixel of the image over a whole frame.

    Same logic as one_pixel, but each input is an array of shape (T, H, W):
    T time steps, H x W pixels. Every pixel can get its own codes.
    vref is a normalized threshold in [0, 1], where 1 means the full well.
    seed: fixes the per-frame random noise (shot and read noise).
    returns: bits, array of shape (T, H, W), values 0 or 1
    """
    video = np.asarray(video, dtype=float)
    exposure = np.asarray(exposure)
    reset = np.asarray(reset)
    vref = np.asarray(vref, dtype=float)

    for name, arr in [("exposure", exposure), ("reset", reset), ("vref", vref)]:
        if arr.shape != video.shape:
            raise ValueError(f"{name} has shape {arr.shape}, expected {video.shape}")

    if vref.min() < 0 or vref.max() > 1:
        raise ValueError("vref must be between 0 and 1")

    rng = np.random.default_rng(seed)
    T, H, W = video.shape
    charge = np.zeros((H, W))
    offset = chip_offset(cfg, H, W)
    bits = np.zeros((T, H, W), dtype=np.uint8)

    for t in range(T):
        charge, bits[t] = sensor_step(charge, video[t], exposure[t], reset[t],
                                      vref[t], cfg, offset, rng)
    return bits
