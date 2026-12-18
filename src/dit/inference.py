
import os
import sys
import torch
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))

sys.path.insert(0, CURRENT_DIR)

from model import ActionConditionedDiT


CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "worldforge_dit_128.pth"
)

LATENT_PATH = os.path.join(
    PROJECT_ROOT,
    "src",
    "dataset",
    "processed",
    "latents.npy"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class WorldForgeInference:

    def __init__(self):

        print("Loading Upgraded WorldForge DiT...")

        self.checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE
        )

        self.timesteps = self.checkpoint["timesteps"]
        self.sampling_steps = 50
        self.latent_dim = self.checkpoint["latent_dim"]

        self.model = ActionConditionedDiT(
            latent_dim=self.latent_dim,
            action_dim=self.checkpoint["action_dim"],
            sequence_length=self.checkpoint["sequence_length"]
        ).to(DEVICE)

        self.model.load_state_dict(
            self.checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.latents = np.load(LATENT_PATH).astype(np.float32)

        if self.latents.shape[1] != self.latent_dim:
            raise ValueError("Latent dimension does not match checkpoint!")

        self.beta = torch.linspace(
            0.0001,
            0.02,
            self.timesteps,
            device=DEVICE
        )

        self.alpha = 1.0 - self.beta

        self.alpha_bar = torch.cumprod(
            self.alpha,
            dim=0
        )

        sequence_length = self.checkpoint["sequence_length"]

        self.context = torch.tensor(
            self.latents[:sequence_length],
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(0)

        print("Upgraded DiT loaded successfully!")
        print("Device:", DEVICE)
        print("Latent shape:", self.latents.shape)
        print("Latent dimension:", self.latent_dim)
        print("Sampling steps:", self.sampling_steps)

    @torch.no_grad()
    def generate(self, action):

        action = torch.tensor(
            action,
            dtype=torch.float32,
            device=DEVICE
        ).reshape(1, 4)

        expected_shape = (
            1,
            self.checkpoint["sequence_length"],
            self.latent_dim
        )

        if self.context.shape != expected_shape:
            raise ValueError("Invalid latent context shape")

        noisy_target = torch.randn(
            (1, self.latent_dim),
            device=DEVICE
        )

        time_steps = torch.linspace(
            self.timesteps - 1,
            0,
            self.sampling_steps,
            device=DEVICE
        ).long()

        for index, t in enumerate(time_steps):

            timestep = t.reshape(1)

            predicted_noise = self.model(
                self.context,
                action,
                timestep,
                noisy_target
            )

            alpha_bar_t = self.alpha_bar[t]

            predicted_clean = (
                noisy_target
                - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise
            ) / torch.sqrt(alpha_bar_t)

            if index == len(time_steps) - 1:

                noisy_target = predicted_clean

            else:

                previous_t = time_steps[index + 1]
                alpha_bar_previous = self.alpha_bar[previous_t]

                noisy_target = (
                    torch.sqrt(alpha_bar_previous) * predicted_clean
                    + torch.sqrt(1.0 - alpha_bar_previous) * predicted_noise
                )

        generated_latent = noisy_target.squeeze(0)

        self.context = torch.cat(
            [
                self.context[:, 1:, :],
                generated_latent.reshape(
                    1, 1, self.latent_dim
                )
            ],
            dim=1
        )

        return generated_latent.cpu().numpy()


if __name__ == "__main__":

    inference = WorldForgeInference()

    test_action = [0.0, 0.0, 0.0, 0.0]

    result = inference.generate(test_action)

    print("\nInference test completed!")
    print("Generated latent shape:", result.shape)
