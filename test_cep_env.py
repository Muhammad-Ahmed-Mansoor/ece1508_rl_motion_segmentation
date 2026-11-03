import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from cep_sim import SensorConfig
from cep_env import CEPEnv

TEST_CFG = SensorConfig(electrons_per_step=100, full_well=1000)


def make_clips(T=8, H=16, W=32, n=3):
    rng = np.random.default_rng(0)
    return [(rng.random((T, H, W)), np.zeros((H, W), bool)) for _ in range(n)]


def test_passes_gymnasium_checker():
    check_env(CEPEnv(make_clips(), TEST_CFG, tile=8), skip_render_check=True)


def test_episode_length_and_shapes():
    env = CEPEnv(make_clips(T=8, H=16, W=32), TEST_CFG, tile=8)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (6, 16, 32)
    assert env.action_space.shape == (3, 2, 4)
    steps, done = 0, False
    while not done:
        obs, reward, done, truncated, info = env.step(env.action_space.sample())
        steps += 1
    assert steps == 8


def test_tile_action_covers_its_block():
    env = CEPEnv(make_clips(H=16, W=32), TEST_CFG, tile=8)
    action = np.zeros((3, 2, 4))
    action[2, 0, 1] = 0.7
    _, _, vref = env.decode_action(action)
    assert np.all(vref[0:8, 8:16] == 0.7)
    assert np.all(vref[8:, :] == 0.0)


def test_exposure_and_reset_are_thresholded():
    env = CEPEnv(make_clips(H=16, W=32), TEST_CFG, tile=8)
    action = np.full((3, 2, 4), 0.6)
    action[0] = 0.4
    exposure, reset, _ = env.decode_action(action)
    assert exposure.max() == 0 and reset.min() == 1


def test_vref_only_control_uses_defaults():
    env = CEPEnv(make_clips(H=16, W=32), TEST_CFG, tile=8, control=("vref",))
    assert env.action_space.shape == (1, 2, 4)
    exposure, reset, vref = env.decode_action(np.full((1, 2, 4), 0.3))
    assert exposure.min() == 1 and reset.max() == 0 and np.allclose(vref, 0.3)


def test_tile_must_divide_image():
    with pytest.raises(ValueError):
        CEPEnv(make_clips(H=16, W=30), TEST_CFG, tile=8)


def test_env_bits_match_sensor_physics():
    clips = [(np.ones((4, 8, 8)), np.zeros((8, 8), bool))]
    env = CEPEnv(clips, TEST_CFG, tile=8)
    env.reset(seed=0)
    action = np.array([[[1.0]], [[0.0]], [[0.15]]])
    firsts = []
    for _ in range(4):
        obs, *_ = env.step(action)
        firsts.append(obs[0, 0, 0])
    assert firsts == [0, 1, 1, 1]
