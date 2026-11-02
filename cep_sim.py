from dataclasses import dataclass
import numpy as np

@dataclass
class SensorConfig:
    """All sensor parameters in one place.

    Every default is a PLACEHOLDER until we get real numbers from the lab.
    Charge is measured in electrons.
    """
    # Electrons collected in one subexposure at intensity 1.0
    electrons_per_step: float = 500.0
    # Full-well capacity: charge cannot go above this
    full_well: float = 8000.0


def one_pixel(intensities, exposure, reset, vref, cfg):
    """Simulate one pixel over several subexposures.
    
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


def simulate(video, exposure, reset, vref, cfg):
    """Simulate every pixel of the image at once.
    
    Same logic as one_pixel, but each input is an array of shape (T, H, W):
    T time steps, H x W pixels. Every pixel can get its own codes.
    vref is a normalized threshold in [0, 1], where 1 means the full well.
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
    thresholds = vref * cfg.full_well

    T, H, W = video.shape
    charge = np.zeros((H, W))
    bits = np.zeros((T, H, W), dtype=np.uint8)

    for t in range(T):
        # 1. Reset: where reset is 1, charge becomes 0; elsewhere unchanged
        charge = np.where(reset[t] == 1, 0.0, charge)
        # 2. Expose: where exposure is 1, add light; then clip at the full well
        charge = np.where(exposure[t] == 1,
                          charge + video[t] * cfg.electrons_per_step, charge)
        charge = np.minimum(charge, cfg.full_well)
        # 3. Compare: every pixel, every step
        bits[t] = charge > thresholds[t]
    return bits
