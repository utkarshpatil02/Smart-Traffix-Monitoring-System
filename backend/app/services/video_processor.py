"""
Video Processor Service
-----------------------
Runs YOLOv8 object detection + ByteTrack multi-object tracking on uploaded videos.
Produces:
  - Annotated output video
  - Per-frame tracking data (list of TrackedObject)
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# COCO class IDs we care about → friendly name
VEHICLE_CLASSES = {
    2: "car",
    3: "motorbike",
    5: "bus",
    7: "truck",
    0: "pedestrian",
    1: "bicycle",
}


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]   # x1, y1, x2, y2
    confidence: float
    frame_number: int
    timestamp_sec: float
    center: Tuple[float, float] = field(init=False)
    velocity: Optional[Tuple[float, float]] = None   # vx, vy in px/frame

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.center = ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass
class FrameResult:
    frame_number: int
    timestamp_sec: float
    objects: List[TrackedObject]
    annotated_frame: Optional[np.ndarray] = None


class VideoProcessor:
    """Run YOLO detection and ByteTrack tracking on a video file."""

    # Colour palette for track IDs
    PALETTE = [
        (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
        (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
        (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
        (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
        (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
    ]

    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.4):
        self.conf = conf
        from ultralytics import YOLO

        self._model = YOLO(model_name)
        logger.info("Loaded YOLO model: %s", model_name)

    # ── Public API ────────────────────────────────────────────────────────────

    def process_video(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float], None]] = None,
        max_frames: Optional[int] = None,
    ) -> List[FrameResult]:
        """
        Process a video file. Returns a list of FrameResult objects.
        Also writes an annotated video to output_path.
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {input_path}")

        self.fps = fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if max_frames:
            total_frames = min(total_frames, max_frames)

        intermediate = Path(output_path).with_suffix(".raw.mp4")
        out = cv2.VideoWriter(
            str(intermediate),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )

        frame_results: List[FrameResult] = []
        prev_centers: Dict[int, Tuple[float, float]] = {}
        frame_idx = 0

        try:
            try:
                if not out.isOpened():
                    raise OSError("Could not create the annotated video.")
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret or (max_frames and frame_idx >= max_frames):
                        break

                    ts = frame_idx / fps
                    objects = self._detect_and_track(frame, frame_idx, ts, prev_centers)

                    # Update prev_centers for velocity computation next frame
                    for obj in objects:
                        prev_centers[obj.track_id] = obj.center

                    annotated = self._draw_annotations(frame.copy(), objects)
                    out.write(annotated)

                    fr = FrameResult(
                        frame_number=frame_idx,
                        timestamp_sec=ts,
                        objects=objects,
                        annotated_frame=None,  # don't store frames in memory
                    )
                    frame_results.append(fr)

                    frame_idx += 1
                    if progress_callback and frame_idx % 10 == 0:
                        progress_callback(frame_idx / max(total_frames, 1))
            finally:
                cap.release()
                out.release()

            if not frame_results:
                raise ValueError("The uploaded video contains no readable frames.")

            from imageio_ffmpeg import get_ffmpeg_exe

            subprocess.run(
                [
                    get_ffmpeg_exe(), "-nostdin", "-loglevel", "error",
                    "-i", str(intermediate), "-an", "-c:v", "libx264",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", output_path,
                ],
                check=True,
            )
        finally:
            intermediate.unlink(missing_ok=True)

        if progress_callback:
            progress_callback(1.0)

        logger.info(f"Processed {frame_idx} frames → {output_path}")
        return frame_results

    # ── Internal ──────────────────────────────────────────────────────────────

    def _detect_and_track(
        self,
        frame: np.ndarray,
        frame_idx: int,
        ts: float,
        prev_centers: Dict[int, Tuple[float, float]],
    ) -> List[TrackedObject]:

        results = self._model.track(
            frame,
            tracker="bytetrack.yaml",
            persist=True,
            conf=self.conf,
            classes=list(VEHICLE_CLASSES),
            verbose=False,
        )

        objects: List[TrackedObject] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for box in boxes:
                if box.id is None:
                    continue
                track_id = int(box.id.item())
                class_id = int(box.cls.item())
                class_name = VEHICLE_CLASSES.get(class_id, "vehicle")
                conf_val = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                obj = TrackedObject(
                    track_id=track_id,
                    class_id=class_id,
                    class_name=class_name,
                    bbox=(x1, y1, x2, y2),
                    confidence=conf_val,
                    frame_number=frame_idx,
                    timestamp_sec=ts,
                )

                # Compute velocity
                if track_id in prev_centers:
                    px, py = prev_centers[track_id]
                    obj.velocity = (obj.center[0] - px, obj.center[1] - py)

                objects.append(obj)
        return objects

    def _draw_annotations(
        self, frame: np.ndarray, objects: List[TrackedObject]
    ) -> np.ndarray:
        for obj in objects:
            color = self.PALETTE[obj.track_id % len(self.PALETTE)]
            x1, y1, x2, y2 = (int(v) for v in obj.bbox)

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label
            label = f"#{obj.track_id} {obj.class_name} {obj.confidence:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - lh - 6), (x1 + lw, y1), color, -1)
            cv2.putText(
                frame, label, (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

            # Center dot
            cx, cy = int(obj.center[0]), int(obj.center[1])
            cv2.circle(frame, (cx, cy), 4, color, -1)

        # Overlay frame info
        cv2.putText(
            frame,
            f"Traffix | {len(objects)} objects",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 120),
            2,
        )
        return frame
