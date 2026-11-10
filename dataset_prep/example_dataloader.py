"""Small example: read one training batch from the processed I2-2000FPS dataset.

From the repository root:
    python dataset_prep/example_dataloader.py
"""

from torch.utils.data import DataLoader

from i2_dataset import I2Dataset


# Change these if you prepared a different resolution or need a smaller batch.
RESOLUTION = "256x128"           # Or "128x64"
BATCH_SIZE = 4
NUM_WORKERS = 2                 # Data loading is much lighter than preprocessing.


def main():
    for split in ("train", "val", "test"):
        dataset = I2Dataset(split=split, resolution=RESOLUTION)
        print(f"{split}: {len(dataset)} clips")

    train_set = I2Dataset(split="train", resolution=RESOLUTION)
    loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=NUM_WORKERS)

    batch = next(iter(loader))
    print("\nOne training batch:")
    print("frames:          ", tuple(batch["frames"].shape))
    print("motion_magnitude:", tuple(batch["motion_magnitude"].shape))
    print("flow_uv:         ", tuple(batch["flow_uv"].shape))
    print("clip IDs:        ", batch["clip_id"])
    print("scene aliases:   ", batch["alias"])
    print("frame range:     ", float(batch["frames"].min()), "to",
          float(batch["frames"].max()))
    print("motion p90:      ", batch["p90_motion"].tolist())

    # batch["frames"] has shape [B,65,1,H,W].
    # The two labels describe motion over the *whole* 65-frame clip:
    # batch["motion_magnitude"] -> [B,1,H,W]
    # batch["flow_uv"]          -> [B,2,H,W] (horizontal, vertical)
    # Labels stay in pixels per original 2000-FPS frame.


if __name__ == "__main__":
    main()
