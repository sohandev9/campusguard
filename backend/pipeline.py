"""
CampusGuard Vision - Backend Pipeline Runner (v3)

Runs the shared detection engine (campusguard_core.CampusGuard: tracking + fall + fight + bags)
as a background worker that pushes annotated frames into frame_queue (MJPEG stream) and
alert events into alert_queue (WebSocket).

Interface used by backend/app.py (unchanged):
    CampusGuardPipeline(video_path, frame_queue=, alert_queue=, stop_event=)
    .start() .stop() .is_running() .processed_frames .alerts

Settings: the "v3" preset of campusguard_core.Settings. Models are loaded once per server
process and reused across sessions.
"""

import os
import sys
import threading
import queue as queue_module
from datetime import datetime, timezone

import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from campusguard_core import Settings, load_models, CampusGuard  # noqa: E402

SETTINGS = Settings.preset("v3")
_MAX_STREAM_WIDTH = 1920            # presentation only, applied after detection/annotation
_models = None
_models_lock = threading.Lock()


def get_models():
    global _models
    with _models_lock:
        if _models is None:
            print("[Pipeline] Loading models...", flush=True)
            _models = load_models(SETTINGS)
            print(f"[Pipeline] Models ready on {_models.device} "
                  f"(fight window {_models.fight_window_s:.2f}s)", flush=True)
        return _models


class CampusGuardPipeline:
    def __init__(self, video_path, frame_queue=None, alert_queue=None, stop_event=None):
        self.video_path = str(video_path)
        self.frame_queue = frame_queue or queue_module.Queue(maxsize=4)
        self.alert_queue = alert_queue or queue_module.Queue()
        self._stop_event = stop_event or threading.Event()
        self._thread = None
        self.processed_frames = 0
        self.alerts = []

    def _emit_alert(self, alert_type, detail, confidence=None, video_t=None):
        alert = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": alert_type,
            "detail": detail,
            "confidence": round(float(confidence), 4) if confidence is not None else None,
            "video_time_s": round(float(video_t), 2) if video_t is not None else None,
        }
        self.alerts.append(alert)
        try:
            self.alert_queue.put_nowait(alert)
        except queue_module.Full:
            pass

    def _push_frame(self, frame):
        H, W = frame.shape[:2]
        if W > _MAX_STREAM_WIDTH:
            r = _MAX_STREAM_WIDTH / W
            frame = cv2.resize(frame, (0, 0), fx=r, fy=r, interpolation=cv2.INTER_AREA)
        try:
            self.frame_queue.put_nowait(frame)
        except queue_module.Full:
            try:
                self.frame_queue.get_nowait()
                self.frame_queue.put_nowait(frame)
            except queue_module.Empty:
                pass

    def _run(self):
        try:
            models = get_models()
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                self._emit_alert("error", f"Could not open video: {self.video_path}")
                return
            cap.release()
            print(f"[Pipeline] Processing {self.video_path}", flush=True)
            for fr in CampusGuard(models, SETTINGS).run(self.video_path, stop_event=self._stop_event):
                for ev in fr.events:
                    self._emit_alert(ev.kind.lower(), ev.detail, ev.confidence, fr.t)
                self.processed_frames += 1
                self._push_frame(fr.frame)
            print(f"[Pipeline] Done. Processed {self.processed_frames} frames.", flush=True)
        except Exception as e:
            print(f"[Pipeline] Error: {e}", flush=True)
            self._emit_alert("error", f"Pipeline error: {str(e)}")

    def start(self):
        self._stop_event.clear()
        self.processed_frames = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2)

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()
