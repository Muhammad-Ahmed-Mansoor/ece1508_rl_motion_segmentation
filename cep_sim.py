import numpy as np

def one_pixel(intensities, exposure, reset, vref):
    """Simulate one pixel over several subexposures.

    intensities: light intensity at each step (0 to 1)
    exposure:    1 = collect light this step, 0 = don't
    reset:       1 = clear the charge at the start of this step
    vref:        comparator threshold at each step (electrons)
    returns:     list of bits, 1 if charge > vref at that step
    """
    charge = 0
    bits = []
    for t in range(len(intensities)):
        # 1. Reset: clear charge first
        if reset[t]:
            charge = 0
        # 2. Expose: collect charge (100 electrons at intensity 1)
        if exposure[t]:
            charge += intensities[t] * 100
        # 3. Compare: happens every step, exposed or not
        bits.append(1 if charge > vref[t] else 0)
    return bits


def simulate(video, exposure, reset, vref):
    """Simulate every pixel of the image at once.

    Same logic as one_pixel, but each input is an array of shape (T, H, W):
    T time steps, H x W pixels. Every pixel can get its own codes.
    returns: bits, array of shape (T, H, W), values 0 or 1
    """
    video = np.asarray(video, dtype=float)
    exposure = np.asarray(exposure)
    reset = np.asarray(reset)
    vref = np.asarray(vref, dtype=float)

    for name, arr in [("exposure", exposure), ("reset", reset), ("vref", vref)]:
        if arr.shape != video.shape:
            raise ValueError(f"{name} has shape {arr.shape}, expected {video.shape}")

    T, H, W = video.shape
    charge = np.zeros((H, W)) 
    bits = np.zeros((T, H, W), dtype=np.uint8)
    
    for t in range(T):
        # 1. Reset: where reset is 1, charge becomes 0; elsewhere unchanged
        charge = np.where(reset[t] == 1, 0.0, charge)
        # 2. Expose: where exposure is 1, add light; elsewhere unchanged
        charge = np.where(exposure[t] == 1, charge + video[t] * 100, charge)
        # 3. Compare: every pixel, every step
        bits[t] = charge > vref[t]
    return bits
