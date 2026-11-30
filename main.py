"""
main.py - entry point.

  python main.py                        -> opens the Tkinter GUI
  python main.py --source webcam        -> OpenCV window with webcam
  python main.py --source my_video.mp4  -> OpenCV window with a video file
Press Q in the OpenCV window to quit.
"""

import argparse
import time
import tkinter as tk

import cv2

from gui import App


def run_console_mode(source):
    from detector import YOLODetector
    from tracker import ObjectTracker, draw_tracks, draw_stats

    is_webcam = str(source).lower() == "webcam"
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if is_webcam else cv2.VideoCapture(source)
    if not cap.isOpened():
        print("[ERROR] Could not open", "the webcam." if is_webcam else f"video file: {source}")
        return

    try:
        detector = YOLODetector()
        tracker = ObjectTracker()
    except Exception as err:
        print("[ERROR]", err)
        cap.release()
        return

    fps, prev = 0.0, time.time()
    print("[INFO] Running... press Q in the video window to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video / no more frames.")
            break

        tracks = tracker.update(detector.detect(frame), frame)
        frame = draw_tracks(frame, tracks)

        now = time.time()
        inst = 1.0 / max(now - prev, 1e-6)
        fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
        prev = now
        frame = draw_stats(frame, fps, len(tracks), len(tracker.unique_ids))

        cv2.imshow("Object Detection and Tracking (press Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Object Detection and Tracking (YOLOv8 + Deep SORT)")
    parser.add_argument("--source", help="'webcam' or path to a video file (skips the GUI)")
    args = parser.parse_args()

    if args.source:
        run_console_mode(args.source)
    else:
        root = tk.Tk()
        App(root)
        root.mainloop()


if __name__ == "__main__":
    main()