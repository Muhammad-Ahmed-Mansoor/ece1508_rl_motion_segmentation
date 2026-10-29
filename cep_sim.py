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
