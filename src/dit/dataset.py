
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class WorldForgeDataset(Dataset):

    def __init__(self, latent_path, action_path, sequence_length=4):

        self.sequence_length = sequence_length

        # Load latent representations
        latents = np.load(latent_path).astype(np.float32)

        # Load action data
        actions = pd.read_csv(action_path)

        action_columns = [
            "action_1",
            "action_2",
            "action_3",
            "action_4"
        ]

        # Validate dataset
        if len(latents) != len(actions):
            raise ValueError("Latent and action counts do not match!")

        if not all(col in actions.columns for col in action_columns):
            raise ValueError("Required action columns are missing!")

        if latents.ndim != 2:
            raise ValueError("Expected 2D latent representations!")

        # Preserve original latent-to-action alignment
        actions = actions.copy()
        actions["_latent_index"] = np.arange(len(latents))

        self.samples = []

        # Prepare sequences separately for each trajectory
        for trajectory, group in actions.groupby("trajectory", sort=True):

            group = group.sort_values("frame_number")

            indices = group["_latent_index"].to_numpy()
            frames = group["frame_number"].to_numpy()

            # Ensure consecutive frames
            if len(frames) > 1 and not np.all(np.diff(frames) == 1):
                raise ValueError(
                    f"Missing or non-consecutive frames in trajectory {trajectory}"
                )

            # Create training samples
            for i in range(sequence_length - 1, len(indices) - 1):

                context_indices = indices[
                    i - sequence_length + 1:i + 1
                ]

                target_index = indices[i + 1]
                action_index = indices[i]

                previous_latents = latents[context_indices]

                current_action = group.iloc[i][action_columns].to_numpy(
                    dtype=np.float32
                )

                next_latent = latents[target_index]

                self.samples.append((
                    previous_latents,
                    current_action,
                    next_latent
                ))

        print("WorldForge Dataset Prepared!")
        print("Total training samples:", len(self.samples))
        print("Sequence length:", sequence_length)
        print("Latent dimension:", latents.shape[1])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        previous_latents, action, target = self.samples[index]

        return (
            torch.tensor(previous_latents, dtype=torch.float32),
            torch.tensor(action, dtype=torch.float32),
            torch.tensor(target, dtype=torch.float32)
        )


if __name__ == "__main__":

    base_path = "src/dataset/processed"

    dataset = WorldForgeDataset(
        latent_path=os.path.join(base_path, "latents.npy"),
        action_path=os.path.join(base_path, "actions.csv"),
        sequence_length=4
    )

    previous, action, target = dataset[0]

    print("\nSample Verification:")
    print("Previous frames shape:", previous.shape)
    print("Action shape:", action.shape)
    print("Target shape:", target.shape)
