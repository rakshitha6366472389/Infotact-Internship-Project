
import cv2
import numpy as np
from pathlib import Path

# Input video
video_path = Path("src/dataset/raw/bair_trajectory_69.mp4")

# Output folder
output_folder = Path("src/dataset/processed/video_frames")

output_folder.mkdir(parents=True, exist_ok=True)

# Load video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("Unable to open video!")
    exit()

frame_count = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    # Resize frame
    frame = cv2.resize(frame, (224, 224))

    # Normalize pixel values
    normalized_frame = frame.astype(np.float32) / 255.0

    # Save normalized data
    np.save(
        str(output_folder / f"frame_{frame_count:05d}.npy"),
        normalized_frame
    )

    # Save image
    processed_frame = (normalized_frame * 255).astype(np.uint8)

    cv2.imwrite(
        str(output_folder / f"frame_{frame_count:05d}.jpg"),
        processed_frame
    )

    frame_count += 1

cap.release()

print("Video processing completed!")
print("Total frames extracted:", frame_count)
