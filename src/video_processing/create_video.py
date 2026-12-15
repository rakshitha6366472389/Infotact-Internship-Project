
import cv2
from pathlib import Path

# Folder containing extracted BAIR frames
frames_folder = Path("src/dataset/frames/trajectory_69")

# Output video location
output_video = Path("src/dataset/raw/bair_trajectory_69.mp4")

# Get all image files
images = sorted([
    file for file in frames_folder.iterdir()
    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if not images:
    raise FileNotFoundError("No frames found!")

# Read first image to get dimensions
first_frame = cv2.imread(str(images[0]))

height, width = first_frame.shape[:2]

# Create video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video = cv2.VideoWriter(
    str(output_video),
    fourcc,
    10,
    (width, height)
)

if not video.isOpened():
    raise RuntimeError("Could not create MP4 video!")

# Add all images to video
for image_path in images:
    frame = cv2.imread(str(image_path))

    if frame is None:
        continue

    frame = cv2.resize(frame, (width, height))
    video.write(frame)

video.release()

print("Video created successfully!")
print("Total frames added:", len(images))
print("Saved video:", output_video)
