
import os
import cv2
import numpy as np
import tensorflow as tf

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DECODER_PATH = os.path.join(
    PROJECT_ROOT,
    "src",
    "dataset",
    "processed",
    "vae_decoder.keras"
)

LATENT_DIM = 128


class WorldForgeDecoder:

    def __init__(self):

        print("Loading upgraded VAE decoder...")

        self.decoder = tf.keras.models.load_model(
            DECODER_PATH,
            compile=False
        )

        print("Upgraded VAE decoder loaded successfully!")

    def decode(self, latent):

        latent = np.asarray(latent, dtype=np.float32)

        if latent.shape != (LATENT_DIM,):
            raise ValueError(
                f"Expected latent shape ({LATENT_DIM},), got {latent.shape}"
            )

        latent = np.expand_dims(latent, axis=0)

        frame = self.decoder.predict(
            latent,
            verbose=0
        )[0]

        frame = np.clip(
            frame * 255,
            0,
            255
        ).astype(np.uint8)

        return frame


if __name__ == "__main__":

    decoder = WorldForgeDecoder()

    test_latent = np.zeros(LATENT_DIM, dtype=np.float32)

    generated_frame = decoder.decode(test_latent)

    print("\nFrame generated successfully!")
    print("Frame shape:", generated_frame.shape)
    print("Frame data type:", generated_frame.dtype)

    output_path = os.path.join(
        PROJECT_ROOT,
        "src",
        "dataset",
        "processed",
        "test_generated_frame.png"
    )

    cv2.imwrite(
        output_path,
        cv2.cvtColor(
            generated_frame,
            cv2.COLOR_RGB2BGR
        )
    )

    print("Saved test frame:", output_path)
