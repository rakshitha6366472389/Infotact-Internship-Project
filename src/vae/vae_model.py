
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

# Project paths
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

FRAME_DIR = os.path.join(
    PROJECT_ROOT, "src", "dataset", "frames"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "src", "dataset", "processed"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_SIZE = 128
LATENT_DIM = 128


# Load and preprocess video frames
def load_frames():

    images = []

    for root, dirs, files in os.walk(FRAME_DIR):

        for file in files:

            if file.lower().endswith((".png", ".jpg", ".jpeg")):

                path = os.path.join(root, file)
                image = cv2.imread(path)

                if image is not None:

                    image = cv2.resize(
                        image,
                        (IMAGE_SIZE, IMAGE_SIZE)
                    )

                    image = cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2RGB
                    )

                    images.append(image / 255.0)

    return np.array(images, dtype=np.float32)


# Build Encoder
encoder_input = layers.Input(
    shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

x = layers.Conv2D(
    32, 3, strides=2, padding="same", activation="relu"
)(encoder_input)

x = layers.Conv2D(
    64, 3, strides=2, padding="same", activation="relu"
)(x)

x = layers.Conv2D(
    128, 3, strides=2, padding="same", activation="relu"
)(x)

x = layers.Flatten()(x)

x = layers.Dense(
    256, activation="relu"
)(x)

z_mean = layers.Dense(LATENT_DIM)(x)
z_log_var = layers.Dense(LATENT_DIM)(x)


# Sampling layer
def sampling(args):

    mean, log_var = args

    epsilon = tf.random.normal(
        shape=tf.shape(mean)
    )

    return mean + tf.exp(0.5 * log_var) * epsilon


z = layers.Lambda(sampling)(
    [z_mean, z_log_var]
)

encoder = Model(
    encoder_input,
    [z_mean, z_log_var, z],
    name="encoder"
)


# Build Decoder
decoder_input = layers.Input(
    shape=(LATENT_DIM,)
)

x = layers.Dense(
    16 * 16 * 128,
    activation="relu"
)(decoder_input)

x = layers.Reshape(
    (16, 16, 128)
)(x)

x = layers.Conv2DTranspose(
    128, 3, strides=2,
    padding="same", activation="relu"
)(x)

x = layers.Conv2DTranspose(
    64, 3, strides=2,
    padding="same", activation="relu"
)(x)

x = layers.Conv2DTranspose(
    32, 3, strides=2,
    padding="same", activation="relu"
)(x)

decoder_output = layers.Conv2D(
    3, 3, padding="same",
    activation="sigmoid"
)(x)

decoder = Model(
    decoder_input,
    decoder_output,
    name="decoder"
)


# VAE Training
class VAE(Model):

    def __init__(self, encoder, decoder):

        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def train_step(self, data):

        with tf.GradientTape() as tape:

            mean, log_var, z = self.encoder(
                data,
                training=True
            )

            reconstruction = self.decoder(
                z,
                training=True
            )

            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(
                    tf.square(data - reconstruction),
                    axis=[1, 2, 3]
                )
            )

            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(
                    1 + log_var
                    - tf.square(mean)
                    - tf.exp(log_var),
                    axis=1
                )
            )

            total_loss = (
                reconstruction_loss + kl_loss
            )

        gradients = tape.gradient(
            total_loss,
            self.trainable_weights
        )

        self.optimizer.apply_gradients(
            zip(gradients, self.trainable_weights)
        )

        return {"loss": total_loss}


# Main training process
if __name__ == "__main__":

    print("Loading video frames...")

    frames = load_frames()

    if len(frames) == 0:

        raise ValueError(
            "No image frames found in src/dataset/frames"
        )

    print("Total frames loaded:", len(frames))
    print("Image shape:", frames.shape)
    print("Latent dimension:", LATENT_DIM)

    vae = VAE(encoder, decoder)

    vae.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        )
    )

    print("\nTraining upgraded VAE...")

    vae.fit(
        frames,
        epochs=20,
        batch_size=16,
        shuffle=True
    )

    print("\nGenerating latent representations...")

    mean, log_var, latent_vectors = encoder.predict(
        frames,
        batch_size=16
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "latents.npy"
        ),
        mean.astype(np.float32)
    )

    encoder.save(
        os.path.join(
            OUTPUT_DIR,
            "vae_encoder.keras"
        )
    )

    decoder.save(
        os.path.join(
            OUTPUT_DIR,
            "vae_decoder.keras"
        )
    )

    print("\nVAE training completed!")
    print("Latent shape:", mean.shape)
    print("Saved upgraded VAE models successfully!")
