
import torch
import torch.nn as nn


class TimestepEmbedding(nn.Module):

    def __init__(self, embedding_dim):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(self, timestep):

        half_dim = self.embedding_dim // 2

        frequencies = torch.exp(
            -torch.arange(
                half_dim,
                device=timestep.device,
                dtype=torch.float32
            ) * (
                torch.log(torch.tensor(
                    10000.0,
                    device=timestep.device
                )) / max(half_dim - 1, 1)
            )
        )

        angles = (
            timestep.float().unsqueeze(1)
            * frequencies.unsqueeze(0)
        )

        embedding = torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles)
            ],
            dim=1
        )

        return self.network(embedding)


class ActionConditionedDiT(nn.Module):

    def __init__(
        self,
        latent_dim=128,
        action_dim=4,
        sequence_length=4,
        hidden_dim=256,
        num_heads=8,
        num_layers=4
    ):
        super().__init__()

        self.latent_dim = latent_dim

        self.latent_projection = nn.Linear(
            latent_dim,
            hidden_dim
        )

        self.action_embedding = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.time_embedding = TimestepEmbedding(
            hidden_dim
        )

        self.position_embedding = nn.Parameter(
            torch.randn(
                1,
                sequence_length + 1,
                hidden_dim
            ) * 0.02
        )

        self.noisy_target_projection = nn.Linear(
            latent_dim,
            hidden_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.output_norm = nn.LayerNorm(
            hidden_dim
        )

        self.noise_prediction = nn.Linear(
            hidden_dim,
            latent_dim
        )

    def forward(
        self,
        previous_latents,
        action,
        timestep,
        noisy_target
    ):

        context = self.latent_projection(
            previous_latents
        )

        action_embedding = self.action_embedding(
            action
        )

        time_embedding = self.time_embedding(
            timestep
        )

        target = self.noisy_target_projection(
            noisy_target
        )

        condition = action_embedding + time_embedding

        target = target + condition

        tokens = torch.cat(
            [
                context,
                target.unsqueeze(1)
            ],
            dim=1
        )

        tokens = tokens + self.position_embedding

        output = self.transformer(tokens)

        predicted_noise = self.noise_prediction(
            self.output_norm(output[:, -1, :])
        )

        return predicted_noise


if __name__ == "__main__":

    model = ActionConditionedDiT(
        latent_dim=128,
        action_dim=4,
        sequence_length=4
    )

    previous_latents = torch.randn(
        2, 4, 128
    )

    action = torch.randn(2, 4)

    timestep = torch.randint(
        0, 1000, (2,)
    )

    noisy_target = torch.randn(
        2, 128
    )

    predicted_noise = model(
        previous_latents,
        action,
        timestep,
        noisy_target
    )

    print("WorldForge Upgraded DiT Model Created!")
    print("Input latent shape:", previous_latents.shape)
    print("Action shape:", action.shape)
    print("Predicted noise shape:", predicted_noise.shape)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )
