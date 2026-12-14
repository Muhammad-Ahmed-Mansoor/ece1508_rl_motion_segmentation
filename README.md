# Reinforcement Learning for Adaptive 1-Bit Image Sensing and Motion Estimation

## 1. Project Overview

Coded-exposure-pixel (CEP) image sensors divide a camera exposure into many short subexposures, during which each pixel can be programmed independently [1]. We consider a camera with three types of per-pixel control codes: 1) exposure code which determines whether light is accumulated, 2) reset code that clears previously accumulated charge, and 3) comparator threshold code that determines the level against which the accumulated charge is compared. After each subexposure, the comparator produces a binary output indicating whether the accumulated charge exceeds the selected threshold.

Together, these codes allow the camera to collect different kinds of information about a scene without requiring a full image readout. We use such a camera for motion estimation, i.e. predicting how fast each region of the scene moves, which also separates moving and static regions.

Motion is estimated by a neural network that receives each binary image together with the exposure, reset and threshold codes used to generate it, and predicts a per-pixel motion map. Our main experiments use a U-Net that reads all subexposures seen so far [2]; earlier whole-frame experiments use a ConvGRU that processes one subexposure at a time [3].

**RL component:** While the estimator can be trained using supervised learning on high-speed video, the best sequence of exposure, reset and threshold codes is not known in advance, since it depends on the scene being observed. Each sensing decision also affects the measurements available for subsequent decisions. We train an RL policy with Proximal Policy Optimization (PPO) [4] to choose the next codes from what the estimator has seen so far, with rewards based on the accuracy of the predicted motion. Our main comparison is between this adaptive policy and a fixed code tile optimized directly by gradient descent, with random and fixed codes as baselines. The earlier whole-frame experiments also train Advantage Actor-Critic (A2C) [5] agents.

## 2. Repository

| Folder | Contents |
|---|---|
| `tile_ppo/` | **Main experiments.** A 16x16 code tile at each subexposure, repeated over the frame. A PPO policy with a co-trained U-Net, compared with a tile learned by gradient descent, random codes and the best fixed statistics. See `tile_ppo/README.md`. |
| `whole_frame/` | Earlier experiments. One code setting for the whole frame at each subexposure: reset probability, exposure probability and threshold. A frozen ConvGRU estimator; PPO and A2C compared with random and fixed codes, on a clean and a noisy sensor. See `whole_frame/README.md`. |
| `dataset_prep/` | Scene annotations, scene-disjoint splits and the scripts used to prepare the dataset. See `dataset_prep/README.md`. |

## 3. Data

We use the I2-2000FPS dataset [6], filmed at 2000 frames per second. Each clip is 65 consecutive frames, one per subexposure, resized to 256×128 grayscale and converted to approximately linear intensity. Motion labels come from Farnebäck optical flow [7] between consecutive frames. Training, validation and test splits are disjoint by scene. The videos and processed clips are not included in this repository.

## References

[1] R. Gulve et al., "A 39,000 Subexposures/s CMOS Image Sensor with Dual-tap Coded-exposure Data-memory Pixel for Adaptive Single-shot Computational Imaging," IEEE VLSI, 2022.
https://doi.org/10.1109/VLSITechnologyandCir46769.2022.9830315

[2] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI, 2015.
https://arxiv.org/abs/1505.04597

[3] Z. Ding et al., "Spatio-Temporal Recurrent Networks for Event-Based Optical Flow Estimation," AAAI, 2022.
https://cdn.aaai.org/ojs/19931/19931-13-23944-1-2-20220628.pdf

[4] J. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv, 2017.
https://arxiv.org/abs/1707.06347

[5] V. Mnih et al., "Asynchronous Methods for Deep Reinforcement Learning," ICML, 2016.
https://arxiv.org/abs/1602.01783

[6] P. Chennuri et al., "Quanta Video Restoration," ECCV, 2024.
https://arxiv.org/abs/2410.14994

[7] G. Farnebäck, "Two-Frame Motion Estimation Based on Polynomial Expansion," SCIA, 2003.
https://doi.org/10.1007/3-540-45103-X_50
