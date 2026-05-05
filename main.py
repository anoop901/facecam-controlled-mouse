import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
import cv2
import time
import numpy as np

model_path = str(Path(__file__).parent / "face_landmarker.task")
screen_width, screen_height = pyautogui.size()
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode


is_mouse_down = False


# Create a face landmarker instance with the live stream mode:
def print_result(
    result: FaceLandmarkerResult, output_image: mp.Image, timestamp_ms: int
):
    global is_mouse_down
    if not result.face_landmarks:
        return

    # Check if the transformation matrix is available
    if not result.facial_transformation_matrixes:
        return

    # Get the 4x4 transformation matrix for the first face
    transform_matrix = result.facial_transformation_matrixes[0]

    # The top-left 3x3 is the rotation matrix
    rotation_matrix = transform_matrix[:3, :3]

    # The 3rd column represents the Z-axis (the vector pointing out of the face)
    forward_vector = rotation_matrix[:, 2]

    # Map [-1, 1] to [0, screen_width] and [0, screen_height]
    # (val + 1) / 2 converts the [-1, 1] range to a [0, 1] range.
    mouse_x = ((-forward_vector[0] / 0.5 + 1) / 2) * screen_width
    mouse_y = ((-forward_vector[1] / 0.5 + 1) / 2) * screen_height
    mouse = [mouse_x, mouse_y]

    pyautogui.moveTo(*mouse)

    # Check for mouth open using blendshapes
    if result.face_blendshapes:
        blendshapes = result.face_blendshapes[0]
        # Find the 'jawOpen' score
        jaw_open_score = next(
            (cat.score for cat in blendshapes if cat.category_name == "jawOpen"), 0.0
        )

        mouth_is_open = jaw_open_score > 0.2  # Threshold can be tweaked

        if mouth_is_open and not is_mouse_down:
            pyautogui.mouseDown()
            is_mouse_down = True
        elif not mouth_is_open and is_mouse_down:
            pyautogui.mouseUp()
            is_mouse_down = False


options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result,
    output_facial_transformation_matrixes=True,
    output_face_blendshapes=True,
)

with FaceLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    last_process_time = 0

    try:
        print("Running without camera window. Press Ctrl+C to exit.")
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            current_time = time.time()

            if current_time - last_process_time >= 0.11:
                last_process_time = current_time

                # Convert the frame received from OpenCV to a MediaPipe Image object.
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

                # Calculate the timestamp in milliseconds
                timestamp_ms = int(time.time() * 1000)

                # Send live image data to perform face landmarking.
                landmarker.detect_async(mp_image, timestamp_ms)

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
