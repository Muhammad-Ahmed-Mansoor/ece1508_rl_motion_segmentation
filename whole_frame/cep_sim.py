from dataclasses import dataclass
import torch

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


def chip_offset(cfg, H, W, device="cpu"):
    """Fixed per-pixel comparator offset for this chip, shape (1, H, W)."""
    if cfg.offset_std > 0:
        chip_gen = torch.Generator().manual_seed(cfg.offset_seed)
        offset = torch.randn((1, H, W), generator=chip_gen) * cfg.offset_std
        return offset.to(device)
    return torch.zeros((1, H, W), device=device)


def sensor_step(charge, frame, exposure, reset, vref, cfg, offset, generator=None):
    """Advance the sensor by ONE subexposure, for a whole batch.

    charge:   (B, 1, H, W) charge before this step
    frame:    (B, 1, H, W) light intensity for this step
    exposure, reset, vref: codes for this step, broadcastable to (B, 1, H, W)
    offset:   (1, H, W) from chip_offset
    generator: torch.Generator for shot and read noise (None = default)
    returns:  (new charge (B, 1, H, W), bits (B, 1, H, W) as 0.0 / 1.0)
    """
    # 1. Reset: where reset is 1, charge becomes 0; elsewhere unchanged
    charge = torch.where(reset == 1, torch.zeros_like(charge), charge)
    # 2. Expose: where exposure is 1, add light; then clip at the full well
    collected = frame * cfg.electrons_per_step
    if cfg.shot_noise:
        collected = torch.poisson(collected, generator=generator)
    charge = torch.where(exposure == 1, charge + collected, charge)
    charge = torch.clamp(charge, max=cfg.full_well)
    # 3. Compare: true charge plus offset and read noise, against the threshold
    measured = charge + offset
    if cfg.read_noise_std > 0:
        noise = torch.randn(charge.shape, generator=generator,
                            device=charge.device, dtype=charge.dtype)
        measured = measured + cfg.read_noise_std * noise
    bits = (measured > vref * cfg.full_well).to(charge.dtype)
    return charge, bits


def simulate(frames, exposure, reset, vref, cfg, seed=None):
    """Simulate a batch of clips over a whole sensor frame.

    frames: (B, T, 1, H, W) light intensity in [0, 1], same shape as
            I2Dataset batches. Runs on whatever device frames are on.
    exposure, reset, vref: codes broadcastable to (B, T, 1, H, W)
            (e.g. (1, T, 1, 1, 1) for one global code per step).
    vref is a normalized threshold in [0, 1], where 1 means the full well.
    seed: fixes the per-frame random noise (shot and read noise).
    returns: bits, (B, T, 1, H, W) of 0.0 / 1.0
    """
    frames = torch.as_tensor(frames, dtype=torch.float32)
    if frames.dim() != 5:
        raise ValueError(f"frames must be (B, T, 1, H, W), got {tuple(frames.shape)}")
    device = frames.device
    B, T, C, H, W = frames.shape

    codes = {}
    for name, code in [("exposure", exposure), ("reset", reset), ("vref", vref)]:
        code = torch.as_tensor(code, dtype=torch.float32, device=device)
        try:
            codes[name] = code.broadcast_to(frames.shape)
        except RuntimeError:
            raise ValueError(f"{name} has shape {tuple(code.shape)}, "
                             f"which does not fit frames {tuple(frames.shape)}")

    if codes["vref"].min() < 0 or codes["vref"].max() > 1:
        raise ValueError("vref must be between 0 and 1")

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    charge = torch.zeros((B, C, H, W), device=device)
    offset = chip_offset(cfg, H, W, device)
    bits = torch.zeros_like(frames)

    for t in range(T):
        charge, bits[:, t] = sensor_step(charge, frames[:, t], codes["exposure"][:, t],
                                         codes["reset"][:, t], codes["vref"][:, t],
                                         cfg, offset, generator)
    return bits
