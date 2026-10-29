from cep_sim import one_pixel

def test_hand_calculated_table():
    bits = one_pixel(
        intensities=[1, 1, 1, 1],
        exposure=[1, 1, 0, 1],
        reset=[0, 0, 0, 1],
        vref=[150, 150, 150, 150],
    )
    assert bits == [0, 1, 1, 0]
