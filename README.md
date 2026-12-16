# CodeAlpha Object Detection and Tracking

A Python app that detects objects in a webcam feed or video file and tracks them with ID numbers in real time.

## Features
- Choose a webcam or a video file from a simple menu
- Detects objects with a pre-trained YOLO model (yolo11n.pt)
- Draws boxes, class labels and tracking IDs on every frame
- Press Q to stop; invalid menu choices and missing files are handled

## How to run
```
python -m pip install -r requirements.txt
python main.py
```
The first run downloads the model, so it needs an internet connection.

## How it works
1. OpenCV reads the video one frame at a time.
2. Each frame goes to the YOLO model through `model.track()`, which finds objects and their boxes.
3. The ByteTrack tracker, included with Ultralytics, links detections across frames so each object keeps the same ID.
4. `results[0].plot()` draws the boxes, labels and IDs, and OpenCV shows the frame.

## Limitations
- Uses a small pre-trained model, so it can miss objects or mislabel them
- It can only detect the object types the model was trained on
- IDs can change when objects overlap or leave and re-enter the frame
- Speed depends on the laptop, since there is no GPU setup
- Only the default webcam (camera 0) is supported

## Future improvements
- Save the output video
- Let the user choose a larger model or filter certain classes
- Count objects or show their paths