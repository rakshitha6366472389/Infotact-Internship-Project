
import cv2
import os
import numpy as np

input_folder = "src/dataset/frames/trajectory_69"
output_folder = "src/dataset/processed/frames"

os.makedirs(output_folder, exist_ok=True)

count = 0

for filename in sorted(os.listdir(input_folder)):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        image_path = os.path.join(input_folder, filename)

        frame = cv2.imread(image_path)

        if frame is None:
            continue

        # Resize frame
        frame = cv2.resize(frame, (224, 224))

        # Normalize pixel values
        frame = frame.astype(np.float32) / 255.0

        # Save processed frame
        processed_frame = (frame * 255).astype(np.uint8)

        output_path = os.path.join(output_folder, filename)

        cv2.imwrite(output_path, processed_frame)

        count += 1

print("Processing completed successfully!")
print("Total processed frames:", count)
