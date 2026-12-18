
import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

BASE_DIR = os.path.join(PROJECT_ROOT, "src", "dataset", "processed")
FRAME_DIR = os.path.join(PROJECT_ROOT, "src", "dataset", "frames")

ENCODER_PATH = os.path.join(BASE_DIR, "vae_encoder.keras")
ACTION_PATH = os.path.join(BASE_DIR, "actions.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "latents.npy")

IMAGE_SIZE = 128


def sampling(args):
    mean, log_var = args
    epsilon = tf.random.normal(shape=tf.shape(mean))
    return mean + tf.exp(0.5 * log_var) * epsilon


print("Loading trained VAE encoder...")

encoder = tf.keras.models.load_model(
    ENCODER_PATH,
    custom_objects={"sampling": sampling},
    safe_mode=False
)

actions = pd.read_csv(ACTION_PATH)

frames = []

print("Loading frames in CSV order...")

for _, row in actions.iterrows():

    trajectory = int(row["trajectory"])
    frame_number = int(row["frame_number"])

    image_path = os.path.join(
        FRAME_DIR,
        f"trajectory_{trajectory}",
        f"frame_{frame_number:03d}.png"
    )

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(image_path)

    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    frames.append(image / 255.0)

frames = np.array(frames, dtype=np.float32)

print("Frames loaded:", len(frames))

print("Generating correctly ordered latents...")

mean, log_var, latent_vectors = encoder.predict(
    frames,
    batch_size=16
)

np.save(OUTPUT_PATH, mean.astype(np.float32))

print("\nLatents regenerated successfully!")
print("Latent shape:", mean.shape)
print("Saved at:", OUTPUT_PATH)
