import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from cep_sim import SensorConfig
from cep_env import CEPEnv, iou

TEST_CFG = SensorConfig(electrons_per_step=100, full_well=1000)


def make_clips(T=8, H=16, W=32, n=3):
    rng = np.random.default_rng(0)
    return [(rng.random((T, H, W)), np.zeros((H, W), bool)) for _ in range(n)]


def test_passes_gymnasium_checker():
    check_env(CEPEnv(make_clips(), TEST_CFG, tile=8), skip_render_check=True)


def test_episode_length_and_shapes():
    env = CEPEnv(make_clips(T=8, H=16, W=32), TEST_CFG, tile=8)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (7, 16, 32)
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


# ---- segmentation reward ----

class FixedSegmenter:
    """Fake segmenter for tests: always predicts the same mask."""

    def __init__(self, mask):
        self.mask = mask.astype(float)
        self.calls = 0

    def reset(self):
        self.calls = 0

    def update(self, bits, exposure, reset, vref):
        self.calls += 1
        return self.mask


def make_masked_clip(T=4, H=8, W=16):
    mask = np.zeros((H, W), bool)
    mask[:, :8] = True
    return [(np.ones((T, H, W)), mask)]


def test_iou():
    a = np.zeros((4, 4), bool); a[:2] = True
    b = np.zeros((4, 4), bool); b[1:3] = True
    assert iou(a, b) == 4 / 12
    assert iou(a, a) == 1.0
    assert iou(np.zeros((2, 2)), np.zeros((2, 2))) == 1.0


def test_no_segmenter_means_zero_reward():
    env = CEPEnv(make_masked_clip(), TEST_CFG, tile=8)
    env.reset(seed=0)
    done = False
    while not done:
        _, reward, done, _, info = env.step(env.action_space.sample())
        assert reward == 0.0 and "iou" not in info


def test_terminal_reward_is_final_iou():
    clips = make_masked_clip()
    perfect = FixedSegmenter(clips[0][1])
    env = CEPEnv(clips, TEST_CFG, tile=8, segmenter=perfect)
    env.reset(seed=0)
    rewards, done = [], False
    while not done:
        _, reward, done, _, info = env.step(env.action_space.sample())
        rewards.append(reward)
    assert rewards == [0.0, 0.0, 0.0, 1.0]
    assert perfect.calls == 4


def test_delta_reward_adds_up_to_final_iou():
    clips = make_masked_clip()
    half_right = np.zeros((8, 16), bool); half_right[:, :4] = True
    env = CEPEnv(clips, TEST_CFG, tile=8, segmenter=FixedSegmenter(half_right),
                 reward_mode="delta")
    env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        _, reward, done, _, info = env.step(env.action_space.sample())
        total += reward
    assert abs(total - 0.5) < 1e-9 and info["iou"] == 0.5


def test_prediction_is_in_observation():
    clips = make_masked_clip()
    env = CEPEnv(clips, TEST_CFG, tile=8, segmenter=FixedSegmenter(clips[0][1]))
    env.reset(seed=0)
    obs, *_ = env.step(env.action_space.sample())
    assert np.array_equal(obs[6], clips[0][1].astype(float))


def test_checker_passes_with_segmenter():
    clips = make_masked_clip()
    check_env(CEPEnv(clips, TEST_CFG, tile=8, segmenter=FixedSegmenter(clips[0][1])),
              skip_render_check=True)
