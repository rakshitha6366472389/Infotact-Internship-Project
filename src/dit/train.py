
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import WorldForgeDataset
from model import ActionConditionedDiT


# Configuration
LATENT_PATH = "src/dataset/processed/latents.npy"
ACTION_PATH = "src/dataset/processed/actions.csv"

CHECKPOINT_DIR = "checkpoints"

# Save upgraded model separately
CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "worldforge_dit_128.pth"
)

LATENT_DIM = 128
ACTION_DIM = 4
SEQUENCE_LENGTH = 4

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
TIMESTEPS = 1000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Diffusion Noise Scheduler
class DiffusionScheduler:

    def __init__(self, timesteps=1000, device="cpu"):

        self.timesteps = timesteps

        self.beta = torch.linspace(
            0.0001,
            0.02,
            timesteps,
            device=device
        )

        self.alpha = 1.0 - self.beta

        self.alpha_bar = torch.cumprod(
            self.alpha,
            dim=0
        )

    def add_noise(self, original, noise, timestep):

        alpha_bar = self.alpha_bar[timestep].unsqueeze(1)

        noisy = (
            torch.sqrt(alpha_bar) * original
            + torch.sqrt(1 - alpha_bar) * noise
        )

        return noisy


def train():

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print("\nLoading upgraded dataset...")

    dataset = WorldForgeDataset(
        latent_path=LATENT_PATH,
        action_path=ACTION_PATH,
        sequence_length=SEQUENCE_LENGTH
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True
    )

    # Create upgraded DiT model
    model = ActionConditionedDiT(
        latent_dim=LATENT_DIM,
        action_dim=ACTION_DIM,
        sequence_length=SEQUENCE_LENGTH
    ).to(DEVICE)

    scheduler = DiffusionScheduler(
        timesteps=TIMESTEPS,
        device=DEVICE
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_function = nn.MSELoss()

    print("\nStarting Upgraded WorldForge DiT Training...")
    print("Device:", DEVICE)
    print("Latent dimension:", LATENT_DIM)
    print("Training samples:", len(dataset))
    print("Epochs:", EPOCHS)

    # Training loop
    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for previous_latents, actions, target_latents in loader:

            previous_latents = previous_latents.to(DEVICE)
            actions = actions.to(DEVICE)
            target_latents = target_latents.to(DEVICE)

            batch_size = target_latents.shape[0]

            noise = torch.randn_like(target_latents)

            timestep = torch.randint(
                0,
                TIMESTEPS,
                (batch_size,),
                device=DEVICE
            )

            noisy_target = scheduler.add_noise(
                target_latents,
                noise,
                timestep
            )

            predicted_noise = model(
                previous_latents,
                actions,
                timestep,
                noisy_target
            )

            loss = loss_function(
                predicted_noise,
                noise
            )

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.6f}"
        )

    # Save upgraded checkpoint
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epochs": EPOCHS,
            "latent_dim": LATENT_DIM,
            "action_dim": ACTION_DIM,
            "sequence_length": SEQUENCE_LENGTH,
            "timesteps": TIMESTEPS
        },
        CHECKPOINT_PATH
    )

    print("\nUpgraded DiT Training Completed!")
    print("Latent dimension:", LATENT_DIM)
    print("Checkpoint saved at:", CHECKPOINT_PATH)


if __name__ == "__main__":
    train()
