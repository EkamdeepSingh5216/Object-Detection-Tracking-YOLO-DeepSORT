"""
gui.py
Tkinter interface: Start Webcam / Upload Video / Stop Detection / Exit,
video display, status, object count and FPS. Press Q to quit.
"""

import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from detector import YOLODetector
from tracker import ObjectTracker, draw_tracks, draw_stats

VIDEO_W, VIDEO_H = 800, 500


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Object Detection and Tracking System")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(False, False)

        self.detector = None
        self.tracker = None
        self.cap = None
        self.running = False
        self.is_webcam = False
        self.prev_time = 0.0
        self.fps = 0.0

        self.build_ui()
        self.show_blank("Press 'Start Webcam' or 'Upload Video'")

        self.root.bind("<q>", lambda e: self.exit_app())
        self.root.bind("<Q>", lambda e: self.exit_app())
        self.root.protocol("WM_DELETE_WINDOW", self.exit_app)

    # ---------------------------------------------------------------- UI
    def build_ui(self):
        tk.Label(self.root, text="Object Detection and Tracking System",
                 font=("Segoe UI", 20, "bold"), bg="#1e1e2e", fg="#89b4fa"
                 ).pack(pady=(12, 2))
        tk.Label(self.root, text="YOLOv8 + Deep SORT   |   Press Q to quit",
                 font=("Segoe UI", 10), bg="#1e1e2e", fg="#a6adc8").pack()

        self.video_label = tk.Label(self.root, bg="black", bd=2, relief="groove")
        self.video_label.pack(padx=15, pady=10)

        bar = tk.Frame(self.root, bg="#1e1e2e")
        bar.pack(pady=5)
        style = dict(font=("Segoe UI", 11, "bold"), width=16, height=2, bd=0,
                     fg="white", cursor="hand2")
        tk.Button(bar, text="Start Webcam", bg="#40a02b",
                  command=self.start_webcam, **style).grid(row=0, column=0, padx=6)
        tk.Button(bar, text="Upload Video", bg="#1e66f5",
                  command=self.upload_video, **style).grid(row=0, column=1, padx=6)
        tk.Button(bar, text="Stop Detection", bg="#df8e1d",
                  command=self.stop_detection, **style).grid(row=0, column=2, padx=6)
        tk.Button(bar, text="Exit", bg="#d20f39",
                  command=self.exit_app, **style).grid(row=0, column=3, padx=6)

        info = tk.Frame(self.root, bg="#313244")
        info.pack(fill="x", padx=15, pady=12)
        self.status_var = tk.StringVar(value="Status: Idle")
        self.count_var = tk.StringVar(value="Objects in frame: 0")
        self.unique_var = tk.StringVar(value="Unique objects tracked: 0")
        self.fps_var = tk.StringVar(value="FPS: 0.0")
        for i, var in enumerate((self.status_var, self.count_var, self.unique_var, self.fps_var)):
            tk.Label(info, textvariable=var, font=("Segoe UI", 11), bg="#313244",
                     fg="#cdd6f4", padx=12, pady=8).grid(row=0, column=i, sticky="w")
            info.columnconfigure(i, weight=1)

    def show_blank(self, message):
        blank = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        cv2.putText(blank, message, (150, VIDEO_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (200, 200, 200), 2)
        self.show_frame(blank)

    def show_frame(self, frame_bgr):
        """Resize a frame to fit the display area (keeping aspect ratio) and show it."""
        h, w = frame_bgr.shape[:2]
        scale = min(VIDEO_W / w, VIDEO_H / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame_bgr, (new_w, new_h))

        canvas = np.zeros((VIDEO_H, VIDEO_W, 3), dtype=np.uint8)
        x0, y0 = (VIDEO_W - new_w) // 2, (VIDEO_H - new_h) // 2
        canvas[y0:y0 + new_h, x0:x0 + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.configure(image=img)
        self.video_label.image = img   # keep a reference

    # ----------------------------------------------------------- Controls
    def start_webcam(self):
        self.start_source(0, is_webcam=True)

    def upload_video(self):
        path = filedialog.askopenfilename(
            title="Select a video file",
            initialdir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_videos"),
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")])
        if path:
            self.start_source(path, is_webcam=False)

    def start_source(self, source, is_webcam):
        self.stop_detection(silent=True)

        # 1) open the video source
        try:
            if is_webcam and os.name == "nt":
                cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(source)
        except Exception as err:
            messagebox.showerror("Error", f"Could not open video source:\n{err}")
            return

        if not cap.isOpened():
            cap.release()
            what = "webcam. Close other apps using the camera and check privacy settings." \
                if is_webcam else "video file. The file may be corrupted or unsupported."
            messagebox.showerror("Error", f"Cannot open the {what}")
            self.status_var.set("Status: Error - source not opened")
            return

        # 2) load YOLO the first time
        if self.detector is None:
            self.status_var.set("Status: Loading YOLO model...")
            self.root.update()
            try:
                self.detector = YOLODetector()
            except Exception as err:
                cap.release()
                messagebox.showerror("Model Error", str(err))
                self.status_var.set("Status: Error - model not loaded")
                return

        # 3) fresh Deep SORT tracker (IDs restart from 1)
        try:
            self.tracker = ObjectTracker()
        except Exception as err:
            cap.release()
            messagebox.showerror("Tracker Error", f"Could not create Deep SORT tracker:\n{err}")
            self.status_var.set("Status: Error - tracker failed")
            return

        self.cap = cap
        self.is_webcam = is_webcam
        self.running = True
        self.prev_time = time.time()
        self.fps = 0.0
        self.status_var.set("Status: Detecting (Webcam)" if is_webcam
                            else "Status: Detecting (Video file)")
        self.update_frame()

    def update_frame(self):
        """Read frame -> YOLO detect -> Deep SORT track -> draw -> show. Repeats itself."""
        if not self.running:
            return

        try:
            ret, frame = self.cap.read()
            if not ret:
                msg = "Camera stopped sending frames" if self.is_webcam else "Video finished"
                self.stop_detection(silent=True)
                self.status_var.set(f"Status: {msg}")
                return

            detections = self.detector.detect(frame)             # YOLO
            tracks = self.tracker.update(detections, frame)      # Deep SORT
            frame = draw_tracks(frame, tracks)

            now = time.time()
            inst = 1.0 / max(now - self.prev_time, 1e-6)
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
            self.prev_time = now

            unique = len(self.tracker.unique_ids)
            frame = draw_stats(frame, self.fps, len(tracks), unique)

            self.count_var.set(f"Objects in frame: {len(tracks)}")
            self.unique_var.set(f"Unique objects tracked: {unique}")
            self.fps_var.set(f"FPS: {self.fps:.1f}")
            self.show_frame(frame)

        except Exception as err:
            self.stop_detection(silent=True)
            self.status_var.set("Status: Error during detection")
            messagebox.showerror("Runtime Error", f"Something went wrong:\n{err}")
            return

        self.root.after(1, self.update_frame)

    def stop_detection(self, silent=False):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if not silent:
            self.status_var.set("Status: Stopped")
            self.show_blank("Detection stopped")

    def exit_app(self):
        self.stop_detection(silent=True)
        self.root.destroy()