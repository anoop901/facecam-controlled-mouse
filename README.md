# Facecam-controlled mouse

A Python script that lets you control your computer's mouse using your webcam and facial movements! 

## Features
- **Head Tracking**: Move your head to control the mouse cursor.
- **Mouth Clicking**: Open your mouth to click and hold (drag). Close your mouth to release.

## How to use

1. Install the required dependencies:
```bash
pip install pyautogui mediapipe opencv-python numpy
```

2. Download the [MediaPipe Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task):
Ensure that the `face_landmarker.task` file is located in the same directory as `main.py` (it can be downloaded from the MediaPipe Face Landmarker documentation).

3. Run the script:
```bash
python main.py
```

4. To stop the script, simply press `Ctrl+C` in your terminal.