import sys
print('SYS PYTHON VERSION' + sys.executable)

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import sys
import numpy as np
import os
import time
import cv2 as cv
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# CONFIGURATION: Must match FFmpeg -s 640x480 and -pix_fmt rgb24
WIDTH = 640
HEIGHT = 480
CHANNELS = 3
FRAME_SIZE = WIDTH * HEIGHT * CHANNELS
last_saved_timestamp = 0
# Build the path to the .task file
model_path = os.path.join(
    SCRIPT_DIR,
    'taskForPoseDetection',
    'pose_landmarker_full.task'
)

# Initialize timer
last_saved_time = time.time()
save_interval = 5  # seconds

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode


# Create a pose landmarker instance with the live stream mode:
def print_result(result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global last_saved_timestamp
    print('pose landmarker result: {}'.format(result))

    rgb_frame = output_image.numpy_view()

    if timestamp_ms - last_saved_timestamp >= 5000:
        annotated_image = draw_landmarks_on_image(rgb_frame, result, timestamp_ms)
        #         annotated_bgr = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
        #         try:
        #             # 4. Save using OpenCV
        #             file_name = f"capture_{timestamp_ms}.jpg"
        #             file_path = os.path.join(SCRIPT_DIR, 'files', file_name)

        last_saved_timestamp = timestamp_ms
    #             cv2.imwrite(file_path, annotated_bgr)
    #             print(f"OpenCV: Saved annotated image to {file_name}", file=sys.stderr)

    #         except Exception as e:
    #             print(f"Error saving image: {e}", file=sys.stderr)


def draw_landmarks_on_image(rgb_image, detection_result, timestamp_ms):
    pose_landmarks_list = detection_result.pose_landmarks.copy()
    
    annotated_image = np.copy(rgb_image)
    for landmark in pose_landmarks_list:
        for landmarkCoordinateBundle in landmark:

            cx, cy = int(landmarkCoordinateBundle.x * WIDTH), int(landmarkCoordinateBundle.y * HEIGHT)
            cv2.circle(annotated_image, (cx, cy), 5, (0, 255, 0), -1)

    status = cv2.imwrite('saved_image_' + str(timestamp_ms) +'.png', annotated_image)

    if status:
        print("Image saved successfully.")
    else:
        print("Error: Image could not be saved.")


#   # Loop through the detected poses to visualize.
#   for idx in range(len(pose_landmarks_list)):
#     pose_landmarks = pose_landmarks_list[idx]

#     # Draw the pose landmarks.
#     pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
#     pose_landmarks_proto.landmark.extend([
#       landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in pose_landmarks
#     ])

#     solutions.drawing_utils.draw_landmarks(
#       annotated_image,
#       pose_landmarks_proto,
#       solutions.pose.POSE_CONNECTIONS,
#       solutions.drawing_styles.get_default_pose_landmarks_style())
#   return annotated_image

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO)

with PoseLandmarker.create_from_options(options) as landmarker:
    
    # The landmarker is initialized. Use it here.
    # ...
    frameNumber = 0
    coordinateList = []
    cap = cv.VideoCapture('0.mp4')
    file_name = 'text.txt'
    fps = cap.get(cv.CAP_PROP_FPS)
    with open(file_name, 'w') as file:
        while cap.isOpened():
            frame_timestamp_ms = int(time.time() * 1000)
            #ret is just a boolean
            ret, frame = cap.read()
            # if frame is read correctly ret is True
            if not ret:
                print("Can't receive frame (stream end?). Exiting ...")
                break
            if not cap.isOpened():
                print("Cannot open video")
                exit()
            mp_image = mp.Image(image_format= mp.ImageFormat.SRGB, data=frame)
            pose_landmarker_result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
            world_coordinate = pose_landmarker_result.pose_world_landmarks
            print('frame ', frameNumber)
            frameNumber = frameNumber + 1
            for landmarkList in world_coordinate:
                text = ''
                for landmark in landmarkList: 
                    #print('found landmark', landmark)
                    x = landmark.x
                    y = landmark.y
                    z = landmark.z
                    #text+= x + ' ' + y + ' ' + z
                    # y = landmarkList[1]
                    # z = landmarkList[2]
                    file.write(f"{x} {y} {z}\n")
                    #print(x)
                file.write("------------------------------------\n")
                #coordinate = x + ' ' + y + ' ' + z
            print('reading the image')
            coordinateList.append(pose_landmarker_result)

            #file.write(pose_landmarker_result)
    # while True:
    #     #capture frame by frame 
    #     print("Python: MediaPipe Landmarker initialized. Waiting for frames...", file=sys.stderr)

    # while True:
        
    #     # Inside your while True loop:
    #     current_time = time.time()
        
    #     # 1. Read the raw bytes from the FFmpeg pipe
    #     raw_frame = sys.stdin.buffer.read(FRAME_SIZE)

    #     if len(raw_frame) != FRAME_SIZE:
    #         if len(raw_frame) == 0:
    #             print("Python: Stream closed.", file=sys.stderr)
    #         else:
    #             print(f"Python: Incomplete frame received ({len(raw_frame)} bytes).", file=sys.stderr)
    #         break

    #     # 2. Convert bytes to NumPy array (RGB)
    #     # FFmpeg provides rgb24, which aligns with MediaPipe's expectations
    #     numpy_frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((HEIGHT, WIDTH, CHANNELS))

    #     # 3. Convert NumPy frame to MediaPipe Image object
    #     # Note: We use SRGB format as it's the standard for RGB input
    #     mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=numpy_frame)

    #     # 4. Feed to MediaPipe
    #     # In LIVE_STREAM mode, we must provide a monotonically increasing timestamp
    #     frame_timestamp_ms = int(time.time() * 1000)
    #     detected_result = landmarker.detect_async(mp_image, frame_timestamp_ms)