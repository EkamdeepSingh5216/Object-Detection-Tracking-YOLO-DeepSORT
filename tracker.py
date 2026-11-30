"""
tracker.py
Object TRACKING using Deep SORT (deep-sort-realtime library),
plus helper functions that draw boxes, labels and statistics.
"""

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort

COLORS = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
]


class ObjectTracker:
    """Wrapper around Deep SORT."""

    def __init__(self):
        self.deepsort = DeepSort(
            max_age=30,            # delete a lost track after 30 frames
            n_init=3,              # need 3 matched frames to confirm a track
            max_cosine_distance=0.4,
            nn_budget=100,
            embedder="mobilenet",  # CNN that describes object appearance
            half=False,            # works on CPU-only laptops
            bgr=True,              # OpenCV frames are BGR
        )
        self.last_info = {}        # last label/confidence for every ID
        self.unique_ids = set()    # every ID ever confirmed

    def update(self, detections, frame):
        """
        Send YOLO detections of the current frame to Deep SORT.
        Returns a list of dicts: {id, bbox:(x1,y1,x2,y2), label, conf}
        """
        tracks = self.deepsort.update_tracks(detections, frame=frame)

        output = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            if track.time_since_update > 2:   # skip "ghost" tracks
                continue

            track_id = int(track.track_id)
            self.unique_ids.add(track_id)

            label = track.get_det_class()
            conf = track.get_det_conf()
            if label is not None:
                self.last_info[track_id] = (label, conf if conf is not None else 0.0)
            label, conf = self.last_info.get(track_id, ("object", 0.0))

            x1, y1, x2, y2 = track.to_ltrb()
            output.append({"id": track_id, "bbox": (int(x1), int(y1), int(x2), int(y2)),
                           "label": label, "conf": conf})
        return output


def draw_tracks(frame, tracks):
    """Draw a coloured box + 'ID 3 person 0.87' label for every tracked object."""
    for t in tracks:
        x1, y1, x2, y2 = t["bbox"]
        color = COLORS[t["id"] % len(COLORS)]
        text = f"ID {t['id']} {t['label']} {t['conf']:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(y1 - th - 8, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 8), color, -1)
        cv2.putText(frame, text, (x1 + 3, top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame


def draw_stats(frame, fps, count, unique):
    """Draw FPS and object counts in the top-left corner."""
    lines = [f"FPS: {fps:.1f}", f"Objects in frame: {count}", f"Unique objects: {unique}"]
    cv2.rectangle(frame, (5, 5), (260, 80), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (12, 27 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
    return frame