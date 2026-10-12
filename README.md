# Reinforcement Learning for Adaptive 1-Bit Image Sensing and Motion Segmentation

## 1. Project Overview

Coded-exposure-pixel (CEP) image sensors divide a camera exposure into many short subexposures, during which each pixel can be programmed independently [1]. We consider a camera with three types of per-pixel control codes: 1) exposure code which determines whether light is accumulated, 2) reset code that clears previously accumulated charge, and 3) comparator reference voltage (Vref) code that determines the threshold against which the accumulated charge is compared. After each subexposure, the comparator produces a binary output indicating whether the accumulated charge exceeds the selected reference voltage.

Together, these codes allow the camera to collect different kinds of information about a scene without requiring a full image readout. We are interested in using such a camera for motion segmentation, i.e. identifying moving and static regions of a scene.

Motion segmentation will be performed by a neural network. We initially propose a ConvGRU-based segmentation network that receives each binary image together with the Vref, exposure, and reset codes used to generate it, and predicts a motion mask [2, 3].

**RL component:** While the segmentation network can be trained using supervised learning on publicly available high-speed video datasets, the best sequence of Vref, exposure, and reset codes is not known in advance, since it depends on the scene being observed. Each sensing decision also affects the measurements available for subsequent decisions. Directly optimizing the codes is one option, but here we shall train an RL policy to choose the next codes from the latest predicted motion mask. We plan to train this policy using Proximal Policy Optimization (PPO). Rewards will reflect improvements in segmentation accuracy and will be based on metrics like IoU or F1-score.

## 2. Key Outputs
A Gymnasium-compatible simulator that converts high-speed video into charge accumulation and 1-bit measurements using programmable per-pixel exposure, reset, and comparator reference-voltage codes.
A trained motion-segmentation model and an RL sensing policy, with examples of their estimated motion masks and chosen sensing patterns.
Results comparing learned sensing against fixed and random baseline patterns.

## 3. Requirements and Preparation Plan
Data: Use the X4K1000FPS [4] dataset. Crop/downsample to 128×128, convert to approximately linear grayscale, and scale intensity values to simulate charge collection. Use existing solutions like RAFT optical flow [5] to generate reference motion masks as labels for training the segmentation network.
Implementation: Build the sensor simulator in Python. First train the segmentation model using fixed and random sensing patterns, then freeze it while training the RL policy. Evaluate segmentation accuracy on held-out video sequences and conduct ablation studies to measure the benefit of RL-based sensing over fixed and random sensing patterns.

### References
[1] R. Gulve et al., "A 39,000 Subexposures/s CMOS Image Sensor with Dual-tap Coded-exposure Data-memory Pixel for Adaptive Single-shot Computational Imaging," IEEE VLSI, 2022.
https://doi.org/10.1109/VLSITechnologyandCir46769.2022.9830315

[2] Z. Ding et al., "Spatio-Temporal Recurrent Networks for Event-Based Optical Flow Estimation," AAAI, 2022.
https://cdn.aaai.org/ojs/19931/19931-13-23944-1-2-20220628.pdf

[3] S. Zhang, L. Sun, and K. Wang, "A Multi-Scale Recurrent Framework for Motion Segmentation With Event Camera," IEEE Access, 2023.
https://doi.org/10.1109/ACCESS.2023.3299597

[4] H. Sim et al., "XVFI: eXtreme Video Frame Interpolation," ICCV, 2021.
https://arxiv.org/abs/2103.16206

[5] Z. Teed and J. Deng, "RAFT: Recurrent All-Pairs Field Transforms for Optical Flow," ECCV, 2020.
https://arxiv.org/abs/2003.12039
