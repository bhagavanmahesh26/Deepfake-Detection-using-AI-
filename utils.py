import cv2
import numpy as np
import os

def extract_frames(video_path, frame_rate=1):
    cap = cv2.VideoCapture(video_path)
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps / frame_rate)

    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_interval == 0:
            frames.append(frame)
        count += 1

    cap.release()
    return frames

def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Unable to load image")
    return [image]  # Return as list for consistency

def preprocess_frame(frame):
    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Resize to model input size
    frame = cv2.resize(frame, (224, 224))
    return frame
