r"""
CampusGuard Vision - shared detection engine (v3).

ONE implementation of tracking + fall + fight + unattended-bag logic, used by
  run_video.py          (offline runs / evaluation)
  main.py               (single-video demo)
  backend/pipeline.py   (dashboard)
so the three can never drift apart again.

    from campusguard_core import Settings, load_models, CampusGuard
    s = Settings.preset("v3")
    models = load_models(s)
    for fr in CampusGuard(models, s).run("clip.mp4"):
        fr.frame      # annotated BGR frame
        fr.clean      # untouched BGR frame
        fr.events     # new alerts this frame: [Event(kind, detail, confidence)]
        fr.t, fr.idx, fr.fight_prob, fr.any_active

Privacy: person boxes + body keypoints only. No faces, no identity / appearance features
(tracker ReID is off), nothing is stored beyond the current short windows.
"""

import os
import sys
import json
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np
import cv2

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(REPO_ROOT, "models")
CONFIGS_DIR = os.path.join(REPO_ROOT, "configs")
sys.path.insert(0, os.path.join(REPO_ROOT, "modules", "fall"))
from fall_rule import FallRule  # noqa: E402
from fall_event import FallEvent  # noqa: E402

# colours (BGR)
RED, ORANGE, YELLOW, GREEN, WHITE = (0, 0, 255), (0, 140, 255), (0, 215, 255), (0, 200, 0), (255, 255, 255)
KIND_COLOR = {"FALL": RED, "FIGHT": ORANGE, "BAG": YELLOW}
BAG_CLASSES = {24: "backpack", 26: "handbag", 28: "suitcase"}
FIGHT_MEAN = np.array([0.43216, 0.394666, 0.37645], np.float32)
FIGHT_STD = np.array([0.22803, 0.22145, 0.216989], np.float32)


# =============================================================== settings
@dataclass
class Settings:
    # tracking / pose
    pose_model: str = "yolo11m-pose.pt"
    imgsz: int = 960
    track_conf: float = 0.25
    tracker: str = "botsort_cctv.yaml"          # looked up in configs/ first
    # fall
    use_fall: bool = True
    fall_logic: str = "event"                   # "event" (v3: drop -> stay low) | "rule" (old)
    # fight
    use_fight: bool = True
    fight_model: str = "fight_r2plus1d_v3_s2.pt"  # retrained v3 model; window from <model>_config.json
    fight_input: str = "crop"                   # full | crop | max  (crop = square around the interacting group)
    fight_gate: bool = True                     # need 2+ people close together ...
    fight_threshold: float = 0.5
    fight_consecutive: int = 2
    fight_check_every_s: float = 0.5
    gate_pair_dist: float = 1.5                 # "close" = centres within this * mean box height
    gate_min_frac: float = 0.2                  # ... in this share of the window's frames
    gate_bypass_prob: float = 0.97              # ... unless the model is this sure
    # bags
    use_bags: bool = True
    object_model: str = "yolov8n.pt"
    bag_conf: float = 0.35
    bag_every: int = 3                          # run the object detector every N frames
    abandon_s: float = 8.0
    bag_owner_dist: float = 1.5                 # person within this * person height owns the bag
    bag_still_frac: float = 0.25                # bag moved more than this * its size -> not still
    # drawing
    draw_debug: bool = False                    # per-person angle / aspect text

    @staticmethod
    def preset(name):
        if name == "v3":
            return Settings()
        if name == "base":                      # the original master behaviour, for comparison
            return Settings(pose_model="yolov8n-pose.pt", imgsz=640, track_conf=0.4,
                            tracker="botsort.yaml", fall_logic="rule", fight_gate=False,
                            fight_model="fight_r2plus1d.pt", fight_input="full")
        raise ValueError(f"unknown preset {name}")

    def update(self, **kw):
        return replace(self, **{k: v for k, v in kw.items() if v is not None})


def find_weights(name):
    for p in (name, os.path.join(MODELS_DIR, name), os.path.join(REPO_ROOT, name)):
        if os.path.exists(p):
            return p
    return name                                  # let ultralytics download it


def find_tracker(name):
    p = os.path.join(CONFIGS_DIR, name)
    return p if os.path.exists(p) else name     # ultralytics built-in (botsort.yaml / bytetrack.yaml)


# =============================================================== models
@dataclass
class Models:
    pose_path: str
    object_model: object = None
    fight_predict: object = None
    fight_window_s: float = 5.0
    device: str = "cpu"


def fight_window_seconds(model_path, default=5.0):
    cfg = os.path.splitext(model_path)[0] + "_config.json"
    if os.path.exists(cfg):
        with open(cfg) as f:
            return float(json.load(f).get("window_s", default))
    return default


def make_fight_predictor(model_path, num_frames=16, size=128, crop=112):
    """predict(list of RGB frames already resized to size x size) -> fight probability."""
    import torch
    import torch.nn as nn
    from torchvision.models.video import r2plus1d_18

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = r2plus1d_18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device).eval()
    mean = torch.from_numpy(FIGHT_MEAN).view(3, 1, 1, 1)
    std = torch.from_numpy(FIGHT_STD).view(3, 1, 1, 1)
    off = (size - crop) // 2

    def predict(frames_small):
        idx = np.linspace(0, len(frames_small) - 1, num_frames).astype(int)
        x = torch.from_numpy(np.stack([frames_small[i] for i in idx])).float() / 255.0
        x = x.permute(3, 0, 1, 2)[:, :, off:off + crop, off:off + crop]
        x = ((x - mean) / std).unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            return torch.softmax(model(x).float(), dim=1)[0, 1].item()

    predict.device = str(device)
    return predict


def load_models(s: Settings):
    from ultralytics import YOLO
    m = Models(pose_path=find_weights(s.pose_model))
    if s.use_bags:
        m.object_model = YOLO(find_weights(s.object_model))
    if s.use_fight:
        fp = find_weights(s.fight_model)
        m.fight_predict = make_fight_predictor(fp)
        m.fight_window_s = fight_window_seconds(fp)
        m.device = m.fight_predict.device
    return m


# =============================================================== fight
def close_pairs(person_boxes, pair_dist):
    """Index pairs of people whose centres are within pair_dist mean-heights."""
    c = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1]) for b in person_boxes]
    out = []
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            if np.hypot(c[i][0] - c[j][0], c[i][1] - c[j][1]) <= pair_dist * (c[i][2] + c[j][2]) / 2:
                out.append((i, j))
    return out


def group_roi(box_hist, W, H, pair_dist, pad=0.25, max_area=0.6):
    """Square around the people who were close to each other during the window (else everybody).
    None = no people, or the group already fills most of the frame (use the full frame)."""
    pts = []
    for boxes in box_hist:
        for i, j in close_pairs(boxes, pair_dist):
            pts += [boxes[i], boxes[j]]
    if not pts:
        pts = [b for boxes in box_hist for b in boxes]
    if not pts:
        return None
    a = np.array(pts, dtype=np.float32)
    x1, y1, x2, y2 = a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max()
    side = min(max(x2 - x1, y2 - y1) * (1 + 2 * pad), W, H)
    if side * side > max_area * W * H:
        return None
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1 = int(np.clip(cx - side / 2, 0, W - side))
    y1 = int(np.clip(cy - side / 2, 0, H - side))
    return x1, y1, x1 + int(side), y1 + int(side)


class FightDetector:
    """Scene-level fight detection on a sliding window of CLEAN frames.
    mode 'full' = whole frame (as trained), 'crop' = square around the interacting group,
    'max' = higher of the two. Gate: alert only if 2+ people were close for part of the
    window, unless the model is very sure (pose often misses tangled fighters)."""

    SIZE, STORE_W = 128, 480

    def __init__(self, predict, fps, s: Settings, window_s=5.0):
        self.predict, self.s = predict, s
        win = int(round(window_s * fps))
        self.buf = deque(maxlen=win)
        self.close = deque(maxlen=win)
        self.mid = deque(maxlen=win)
        self.boxes = deque(maxlen=win)
        self.scale = None
        self.min_frames = max(16, int(win * 0.5))
        self.every = max(1, int(round(s.fight_check_every_s * fps)))
        self.prob, self.streak, self.active = 0.0, 0, False
        self.checks = []                         # (frame, prob, close_frac, prob_full, prob_crop)

    def _crop_prob(self):
        h, w = self.mid[0].shape[:2]
        roi = group_roi(list(self.boxes), w, h, self.s.gate_pair_dist)
        if roi is None:
            return None
        x1, y1, x2, y2 = roi
        return self.predict([cv2.resize(f[y1:y2, x1:x2], (self.SIZE, self.SIZE)) for f in self.mid])

    def update(self, clean_bgr, idx, person_boxes):
        """returns (prob, active, started, ended)"""
        rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        self.buf.append(cv2.resize(rgb, (self.SIZE, self.SIZE)))
        self.close.append(bool(close_pairs(person_boxes, self.s.gate_pair_dist)))
        if self.s.fight_input != "full":
            if self.scale is None:
                self.scale = min(1.0, self.STORE_W / rgb.shape[1])
            k = self.scale
            self.mid.append(cv2.resize(rgb, (0, 0), fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else rgb)
            self.boxes.append([tuple(v * k for v in b) for b in person_boxes])
        started = ended = False
        if len(self.buf) >= self.min_frames and idx % self.every == 0:
            p_full = self.predict(list(self.buf))
            p_crop = self._crop_prob() if self.s.fight_input != "full" else None
            if self.s.fight_input == "crop" and p_crop is not None:
                self.prob = p_crop
            elif self.s.fight_input == "max" and p_crop is not None:
                self.prob = max(p_full, p_crop)
            else:
                self.prob = p_full
            close_frac = float(np.mean(self.close))
            self.checks.append((idx, self.prob, close_frac, p_full, -1.0 if p_crop is None else p_crop))
            ok = self.prob >= self.s.fight_threshold
            if self.s.fight_gate and close_frac < self.s.gate_min_frac and self.prob < self.s.gate_bypass_prob:
                ok = False
            self.streak = self.streak + 1 if ok else 0
            now = self.streak >= self.s.fight_consecutive
            started, ended = now and not self.active, self.active and not now
            self.active = now
        return self.prob, self.active, started, ended


# =============================================================== bags
class BagWatcher:
    """A bag is 'unattended' once nobody has been near it AND it has not moved for abandon_s.
    Distances scale with the size of the people / bag (works at any resolution or distance)."""

    def __init__(self, fps, s: Settings):
        self.fps, self.s = fps, s
        self.bags, self.next_id = {}, 0
        self.person_h = deque(maxlen=int(fps * 10))

    def update(self, frame_idx, bag_boxes, person_boxes):
        """returns list of (bag_id, box, is_unattended, seconds_alone)"""
        for b in person_boxes:
            self.person_h.append(b[3] - b[1])
        ph = float(np.median(self.person_h)) if self.person_h else 150.0
        owner_px = self.s.bag_owner_dist * ph
        pcs = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in person_boxes]
        out, seen = [], set()
        for box in bag_boxes:
            x1, y1, x2, y2 = box
            c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            size = max(x2 - x1, y2 - y1, 1.0)
            bid, best = None, None
            for k, b in self.bags.items():
                d = np.linalg.norm(c - b["c"])
                if k not in seen and d < 0.75 * size and (best is None or d < best):
                    bid, best = k, d
            if bid is None:
                bid, self.next_id = self.next_id, self.next_id + 1
                self.bags[bid] = {"c": c, "still": frame_idx, "owner": frame_idx}
            seen.add(bid)
            b = self.bags[bid]
            if np.linalg.norm(c - b["c"]) > self.s.bag_still_frac * size:
                b["still"] = frame_idx
            b["c"], b["seen"] = c, frame_idx
            if any(np.hypot(c[0] - px, c[1] - py) < owner_px for px, py in pcs):
                b["owner"] = frame_idx
            alone = (frame_idx - b["owner"]) / self.fps
            still = (frame_idx - b["still"]) / self.fps
            out.append((bid, box, alone >= self.s.abandon_s and still >= self.s.abandon_s, alone))
        # forget bags not seen for 2 s (detector flicker shorter than that keeps the timer)
        for k in [k for k, b in self.bags.items() if frame_idx - b.get("seen", frame_idx) > 2 * self.fps]:
            del self.bags[k]
        return out


# =============================================================== engine
@dataclass
class Event:
    kind: str                # FALL | FIGHT | BAG
    detail: str
    confidence: float = None


@dataclass
class FrameResult:
    idx: int
    t: float
    frame: np.ndarray
    clean: np.ndarray
    events: list = field(default_factory=list)
    fight_prob: float = 0.0
    any_active: bool = False
    person_boxes: list = field(default_factory=list)


class CampusGuard:
    def __init__(self, models: Models, s: Settings):
        self.m, self.s = models, s
        self.fight = None                        # exposed after run() starts (for fight logs)
        self.fps = 30.0

    def run(self, source, stop_event=None):
        """Generator of FrameResult for every frame of `source` (file path / stream URL)."""
        from ultralytics import YOLO
        s, m = self.s, self.m
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        fps = fps if 1 < fps < 240 else 30.0
        self.fps = fps

        fall = None
        if s.use_fall:
            fall = FallEvent(fps=fps) if s.fall_logic == "event" else FallRule(fps=fps)
        self.fight = FightDetector(m.fight_predict, fps, s, m.fight_window_s) if s.use_fight else None
        bags = BagWatcher(fps, s) if s.use_bags else None
        alerted_bags, last_bags = set(), []
        pose = YOLO(m.pose_path)                  # fresh model = fresh tracker for every source

        stream = pose.track(source=source, tracker=find_tracker(s.tracker), persist=True,
                            conf=s.track_conf, imgsz=s.imgsz, classes=[0], stream=True, verbose=False)
        for idx, r in enumerate(stream):
            if stop_event is not None and stop_event.is_set():
                break
            clean = r.orig_img
            frame = clean.copy()
            H, W = frame.shape[:2]
            res = FrameResult(idx=idx, t=idx / fps, frame=frame, clean=clean)

            # ---- people + falls
            if r.boxes is not None and r.boxes.id is not None:
                ids = r.boxes.id.cpu().numpy().astype(int)
                boxes = r.boxes.xyxy.cpu().numpy()
                kxy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
                kconf = None
                if r.keypoints is not None and getattr(r.keypoints, "conf", None) is not None:
                    kconf = r.keypoints.conf.cpu().numpy()
                for i, tid in enumerate(ids):
                    x1, y1, x2, y2 = boxes[i].astype(int)
                    res.person_boxes.append((x1, y1, x2, y2))
                    color, label = GREEN, f"ID:{tid}"
                    if fall is not None:
                        kp = kxy[i] if kxy is not None and i < len(kxy) else np.zeros((17, 2), np.float32)
                        kc = kconf[i] if kconf is not None and i < len(kconf) else np.ones(17, np.float32)
                        alert, new_alert, score, why = fall.update(tid, boxes[i], kp, kc, idx, (W, H))
                        if alert:
                            color, label, res.any_active = RED, f"ID:{tid} FALL", True
                        if new_alert:
                            res.events.append(Event("FALL", f"ID:{tid}  {why}", score))
                        if s.draw_debug:
                            ang, ar, sc = fall.debug.get(tid, (float("nan"), 0.0, 0.0))
                            cv2.putText(frame, f"ang {ang:.0f} ar {ar:.2f} s {sc:.2f}",
                                        (x1, min(y2 + 22, H - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(frame, label, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if fall is not None:
                fall.prune(idx)

            # ---- fight (scene level, clean frames)
            if self.fight is not None:
                prob, active, started, _ = self.fight.update(clean, idx, res.person_boxes)
                res.fight_prob = prob
                if started:
                    res.events.append(Event("FIGHT", f"p={prob:.2f}", prob))
                if active:
                    res.any_active = True
                    sc = max(0.5, W / 1400)
                    cv2.rectangle(frame, (0, 0), (W - 1, H - 1), ORANGE, max(10, W // 100))
                    cv2.putText(frame, "FIGHT DETECTED", (W // 2 - int(150 * sc), 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2 * sc, ORANGE, 3)
                # live fight probability, bottom-left (as in the original pipeline)
                fs = max(0.5, W / 1280) * 0.7
                txt = f"fight_prob: {prob:.2f}"
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
                cv2.rectangle(frame, (12, H - 20 - th - 8), (12 + tw + 16, H - 12), (0, 0, 0), -1)
                cv2.putText(frame, txt, (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, fs,
                            ORANGE if prob >= s.fight_threshold else (255, 255, 255), 2)

            # ---- unattended bags (object detector every bag_every frames, on the clean frame)
            if bags is not None:
                if idx % max(1, s.bag_every) == 0:
                    det = m.object_model(clean, conf=s.bag_conf, verbose=False)[0]
                    bag_boxes = []
                    if det.boxes is not None:
                        for b, c in zip(det.boxes.xyxy.cpu().numpy(), det.boxes.cls.cpu().numpy()):
                            if int(c) in BAG_CLASSES:
                                bag_boxes.append(tuple(float(v) for v in b))
                    last_bags = bags.update(idx, bag_boxes, res.person_boxes)
                for bid, (bx1, by1, bx2, by2), unattended, alone in last_bags:
                    bx1, by1, bx2, by2 = int(bx1), int(by1), int(bx2), int(by2)
                    col = RED if unattended else YELLOW
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), col, 2)
                    cv2.putText(frame, f"UNATTENDED BAG {alone:.0f}s" if unattended else f"bag {alone:.0f}s",
                                (bx1, max(by1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                    if unattended:
                        res.any_active = True
                        if bid not in alerted_bags:
                            alerted_bags.add(bid)
                            res.events.append(Event("BAG", f"bag#{bid} alone {alone:.0f}s", 1.0))
            yield res
