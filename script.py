import os
import time
import cv2 as cv
import numpy as np
import mediapipe as mp
from pathlib import Path


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, "NIHQ5_Left_Arm")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

model_path = os.path.join(
    SCRIPT_DIR,
    "taskForPoseDetection",
    "pose_landmarker_full.task"
)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO
)


def process_video(landmarker, video_path):

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    parent_dir = video_path.split(os.sep)[-2]
    print('parent dir is', parent_dir)
    os.path.join(OUTPUT_DIR, f"{video_name}.txt")
    output_txt = os.path.join(OUTPUT_DIR + '/'+ parent_dir ,f"{video_name}.txt")
    print('output path is', output_txt)
    cap = cv.VideoCapture(video_path)
    if(not os.path.exists(os.path.join(OUTPUT_DIR, parent_dir))):
        os.makedirs(os.path.join(OUTPUT_DIR, parent_dir))
    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return
    print(f"\nProcessing: {video_name}")

    frame_number = 0

    with open(output_txt, "w") as file:
        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            timestamp_ms = int(time.time() * 1000)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame
            )

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            world_coords = result.pose_world_landmarks

            # file.write(f"FRAME {frame_number}\n")

            for landmark_list in world_coords:
                for landmark in landmark_list:
                    file.write(
                        f"{landmark.x} {landmark.y} {landmark.z}\n"
                    )
                file.write("------------------------------------\n")

            frame_number += 1

    cap.release()
    print(f"Saved -> {output_txt}")


def main():
    video_extensions = (".mp4", ".avi", ".mov", ".mkv", ".MOV", ".MP4", ".AVI", ".MKV")
    video_files = [              
    ]
    for(root, dirs, files) in os.walk(INPUT_DIR):
       for dir in dirs:
           dir_path = os.path.join(root, dir)
           for file in os.listdir(dir_path):
               if file.endswith(video_extensions):
                   video_files.append(os.path.join(dir_path, file))
    

    if not video_files:
        print("No videos found in sample_data/")
        return

    with PoseLandmarker.create_from_options(options) as landmarker:
        for video in video_files:
            process_video(landmarker, video)


if __name__ == "__main__":
    main()