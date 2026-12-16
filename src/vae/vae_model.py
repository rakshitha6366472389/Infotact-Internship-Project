
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

# Project paths
FRAME_DIR = "src/dataset/frames"
OUTPUT_DIR = "src/dataset/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load and preprocess video frames
def load_frames():
    images = []

    for root, dirs, files in os.walk(FRAME_DIR):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                path = os.path.join(root, file)
                image = cv2.imread(path)

                if image is not None:
                    image = cv2.resize(image, (64, 64))
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    images.append(image / 255.0)

    return np.array(images, dtype=np.float32)


# Build VAE
latent_dim = 32

encoder_input = layers.Input(shape=(64, 64, 3))
x = layers.Conv2D(32, 3, strides=2, activation="relu", padding="same")(encoder_input)
x = layers.Conv2D(64, 3, strides=2, activation="relu", padding="same")(x)
x = layers.Flatten()(x)
x = layers.Dense(128, activation="relu")(x)

z_mean = layers.Dense(latent_dim)(x)
z_log_var = layers.Dense(latent_dim)(x)

def sampling(args):
    mean, log_var = args
    epsilon = tf.random.normal(shape=tf.shape(mean))
    return mean + tf.exp(0.5 * log_var) * epsilon

z = layers.Lambda(sampling)([z_mean, z_log_var])

encoder = Model(encoder_input, [z_mean, z_log_var, z], name="encoder")

# Decoder
decoder_input = layers.Input(shape=(latent_dim,))
x = layers.Dense(16 * 16 * 64, activation="relu")(decoder_input)
x = layers.Reshape((16, 16, 64))(x)
x = layers.Conv2DTranspose(64, 3, strides=2, activation="relu", padding="same")(x)
x = layers.Conv2DTranspose(32, 3, strides=2, activation="relu", padding="same")(x)
decoder_output = layers.Conv2D(3, 3, activation="sigmoid", padding="same")(x)

decoder = Model(decoder_input, decoder_output, name="decoder")


class VAE(Model):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def train_step(self, data):
        with tf.GradientTape() as tape:
            mean, log_var, z = self.encoder(data, training=True)
            reconstruction = self.decoder(z, training=True)

            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(tf.square(data - reconstruction), axis=[1, 2, 3])
            )

            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(
                    1 + log_var - tf.square(mean) - tf.exp(log_var),
                    axis=1
                )
            )

            total_loss = reconstruction_loss + kl_loss

        gradients = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))

        return {"loss": total_loss}


# Main training process
if __name__ == "__main__":
    print("Loading video frames...")
    frames = load_frames()

    if len(frames) == 0:
        raise ValueError("No image frames found in src/dataset/frames")

    print("Total frames loaded:", len(frames))

    vae = VAE(encoder, decoder)
    vae.compile(optimizer=tf.keras.optimizers.Adam())

    print("Training VAE...")
    vae.fit(frames, epochs=5, batch_size=32, shuffle=True)

    print("Generating latent representations...")
    mean, log_var, latent_vectors = encoder.predict(
        frames, batch_size=32
    )

    np.save(
        os.path.join(OUTPUT_DIR, "latents.npy"),
        latent_vectors
    )

    encoder.save(os.path.join(OUTPUT_DIR, "vae_encoder.keras"))
    decoder.save(os.path.join(OUTPUT_DIR, "vae_decoder.keras"))

    print("VAE training completed!")
    print("Latent representations saved to:", 
          os.path.join(OUTPUT_DIR, "latents.npy"))
    print("Latent vector shape:", latent_vectors.shape)
