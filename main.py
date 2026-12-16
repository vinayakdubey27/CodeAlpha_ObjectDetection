"""Real-time object detection and tracking with YOLO and OpenCV."""
import os

import cv2
from ultralytics import YOLO

MODEL_NAME = "yolo11n.pt"   # small pre-trained model, downloads on first run


def open_video():
    """Asks the user for a source and returns an opened video, or None."""
    while True:
        choice = input("1) Webcam  2) Video file  3) Quit\nChoose: ").strip()
        if choice == "3":
            return None
        if choice == "1":
            video = cv2.VideoCapture(0)
        elif choice == "2":
            path = input("Video file path: ").strip().strip('"')
            if not os.path.isfile(path):
                print("File not found. Try again.")
                continue
            video = cv2.VideoCapture(path)
        else:
            print("Invalid choice. Enter 1, 2 or 3.")
            continue

        if video.isOpened():
            return video
        print("Could not open that source. Is another app using the camera?")


def main():
    video = open_video()
    if video is None:
        return

    print("Loading model...")
    model = YOLO(MODEL_NAME)
    print("Running. Click the video window and press Q to stop.")

    while True:
        success, frame = video.read()
        if not success:          # end of file or camera problem
            break

        # Detect objects and track them; persist=True keeps IDs between frames
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

        # plot() draws boxes, class labels and tracking IDs on the frame
        cv2.imshow("Object Detection and Tracking", results[0].plot())

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()