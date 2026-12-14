import tensorflow as tf
import numpy as np
import cv2
import os
import csv

# Dataset location
DATASET_PATH = "src/dataset/raw/bair_test_traj_0_to_255.tfrecords"

# Output folders
FRAME_DIR = "src/dataset/frames"
ACTION_DIR = "src/dataset/processed"

os.makedirs(FRAME_DIR, exist_ok=True)
os.makedirs(ACTION_DIR, exist_ok=True)

action_file = os.path.join(ACTION_DIR, "actions.csv")

# Read TFRecord dataset
dataset = tf.data.TFRecordDataset(DATASET_PATH)

trajectory_count = 0
total_frames = 0

with open(action_file, "w", newline="") as csvfile:

    writer = csv.writer(csvfile)
    writer.writerow([
        "trajectory",
        "frame_number",
        "action_1",
        "action_2",
        "action_3",
        "action_4"
    ])

    for record in dataset:

        example = tf.train.Example()
        example.ParseFromString(record.numpy())

        features = example.features.feature

        trajectory_count += 1

        trajectory_folder = os.path.join(
            FRAME_DIR,
            f"trajectory_{trajectory_count}"
        )

        os.makedirs(trajectory_folder, exist_ok=True)

        frame_number = 0

        while True:

            action_key = f"{frame_number}/action"

            if action_key not in features:
                break

            action = list(
                features[action_key].float_list.value
            )

            if len(action) == 0:
                break

            image_key = f"{frame_number}/image_aux1/encoded"

            if image_key not in features:
                print("Image not found:", image_key)
                break

            image_bytes = features[
                image_key
            ].bytes_list.value[0]

            # BAIR images are raw 64x64 RGB pixels
            image = np.frombuffer(
                image_bytes,
                dtype=np.uint8
            ).reshape(64, 64, 3)

            # Resize image
            resized = cv2.resize(
                image,
                (128, 128)
            )

            # Save frame
            frame_path = os.path.join(
                trajectory_folder,
                f"frame_{frame_number:03d}.png"
            )

            cv2.imwrite(
                frame_path,
                cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
            )

            # Save actual robot action vector
            writer.writerow([
                trajectory_count,
                frame_number,
                *action
            ])

            frame_number += 1
            total_frames += 1

        print(
            f"Trajectory {trajectory_count}: "
            f"{frame_number} frames extracted"
        )

print("\nDataset extraction completed!")
print("Total trajectories:", trajectory_count)
print("Total frames:", total_frames)
print("Actions saved:", action_file)