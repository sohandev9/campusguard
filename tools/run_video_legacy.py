r"""
CampusGuard Vision - run the whole pipeline on a video and SEE when alarms fire.

Save as: D:\hackathon\campusguard\run_video.py      (repo root, next to main.py)

Usage (from the repo root, with the campusguard environment active):
  python run_video.py --video D:\clips\falls\clip1.mp4
  python run_video.py --video D:\clips\normal                 (every video in a folder)
  python run_video.py --video clip.mp4 --no-bags              (switch a module off)
  python run_video.py --video D:\clips\check --pose yolo11m-pose.pt --imgsz 960          --conf 0.25 --tracker configsotsort_cctv.yaml --tag m960     (CCTV settings)

--tag is added to the output names (<clip>_<tag>_alerts.csv) so different settings
can be compared side by side with evaluate_events.py.

For every video it writes two files into  data\out\ :
  <clip>_alerts.mp4  annotated video: clock in the corner, a live "ALERT LOG" panel,
                     red boxes on fallers, orange frame + banner during a fight,
                     boxes on bags that are left alone
  <clip>_alerts.csv  every alarm with its time in seconds
and it prints the same list in the terminal, e.g.
  00:04.9   FALL    ID:3  p=0.97

Standalone: does not import main.py or the backend. Fall detection uses the rule-based
detector in modules\fall\fall_rule.py (torso flat + wide box, held ~0.5 s).
Under every person the video shows:  ang = torso angle (0 upright, 90 flat),
ar = box width/height, s = how "lying" the last 0.5 s were (alert fires at s >= 0.8).
"""

import os
import sys
import csv
import time
import argparse
from collections import deque

import numpy as np
import cv2

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "modules", "fall"))
from fall_rule import FallRule  # noqa: E402
from fall_event import FallEvent  # noqa: E402

MODELS_DIR = os.path.join(REPO_ROOT, "models")
FIGHT_MODEL_PATH = os.path.join(MODELS_DIR, "fight_r2plus1d.pt")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "data", "out")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")

# ---------------- settings ----------------
TRACK_CONF = 0.4
# fight (same values as the validated main.py)
FIGHT_WINDOW_SECONDS = 5.0
FIGHT_CHECK_EVERY_SECONDS = 0.5
FIGHT_THRESHOLD = 0.5
FIGHT_CONSECUTIVE = 2
FIGHT_NUM_FRAMES = 16
FIGHT_SIZE = 128
FIGHT_CROP = 112
# fight gate (--fight-gate): only alert when people are actually close together
GATE_PAIR_DIST = 1.5      # two people "close" if centre distance <= this * their mean box height
GATE_MIN_FRAC = 0.2       # ... in at least this share of the window's frames
GATE_BYPASS_PROB = 0.97   # model this sure -> alert even if people were not seen close
                          # (pose often misses tangled/occluded fighters)
# tuned with tools/tune_fight.py on 29 RWF val fights + 99 no-fight clips:
#   no gate: 20/29 fights, 14/99 false-alarm clips   ->   gate: 20/29, 2/99
# bags
BAG_CLASSES = {24: "backpack", 26: "handbag", 28: "suitcase"}
BAG_CONF = 0.35
STATIONARY_PIXELS = 25
NEARBY_PERSON_PX = 150
ABANDON_SECONDS = 8.0
# colours (BGR)
RED, ORANGE, YELLOW, GREEN, WHITE = (0, 0, 255), (0, 140, 255), (0, 215, 255), (0, 200, 0), (255, 255, 255)
KIND_COLOR = {"FALL": RED, "FIGHT": ORANGE, "BAG": YELLOW}
# ------------------------------------------


def find_weights(name):
    for p in (os.path.join(MODELS_DIR, name), os.path.join(REPO_ROOT, name)):
        if os.path.exists(p):
            return p
    return name                                  # let ultralytics download it


def fmt_time(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


# ---------------- alert log ----------------
class AlertLog:
    def __init__(self):
        self.items = []                          # (time_s, kind, detail)

    def add(self, t, kind, detail):
        self.items.append((float(t), kind, detail))
        print(f"  {fmt_time(t)}   {kind:<6} {detail}", flush=True)

    def latest(self, n):
        return self.items[-n:]

    def save_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "type", "detail"])
            for t, k, d in self.items:
                w.writerow([f"{t:.2f}", k, d])

    def counts(self):
        out = {}
        for _, k, _ in self.items:
            out[k] = out.get(k, 0) + 1
        return out


# ---------------- fight ----------------
def fight_window_seconds(model_path):
    """Window length the model was trained for (v3 models store it in <model>_config.json)."""
    import json
    cfg = os.path.splitext(model_path)[0] + "_config.json"
    if os.path.exists(cfg):
        with open(cfg) as f:
            return float(json.load(f).get("window_s", FIGHT_WINDOW_SECONDS))
    return FIGHT_WINDOW_SECONDS


def make_fight_predictor(model_path=FIGHT_MODEL_PATH):
    """Loads the R(2+1)D fight model once; returns predict(frames_small_rgb_list) -> prob."""
    import torch
    import torch.nn as nn
    from torchvision.models.video import r2plus1d_18

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = r2plus1d_18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device).eval()
    mean = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
    std = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)

    def predict(frames_small):
        """frames_small: list of RGB frames already resized to FIGHT_SIZE x FIGHT_SIZE."""
        idx = np.linspace(0, len(frames_small) - 1, FIGHT_NUM_FRAMES).astype(int)
        x = torch.from_numpy(np.stack([frames_small[i] for i in idx])).float() / 255.0
        x = x.permute(3, 0, 1, 2)
        off = (FIGHT_SIZE - FIGHT_CROP) // 2
        x = x[:, :, off:off + FIGHT_CROP, off:off + FIGHT_CROP]
        x = ((x - mean) / std).unsqueeze(0).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            return torch.softmax(model(x).float(), dim=1)[0, 1].item()

    return predict


def people_close(person_boxes):
    """True if any two people are within GATE_PAIR_DIST mean-heights of each other."""
    c = [((x1 + x2) / 2, (y1 + y2) / 2, y2 - y1) for x1, y1, x2, y2 in person_boxes]
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            d = np.hypot(c[i][0] - c[j][0], c[i][1] - c[j][1])
            if d <= GATE_PAIR_DIST * (c[i][2] + c[j][2]) / 2:
                return True
    return False


CROP_STORE_W = 480        # crop mode keeps the window at this width (memory: ~150 x 480x270)
CROP_PAD = 0.25           # padding around the group, as a share of its size
CROP_MAX_AREA = 0.6       # group box bigger than this share of the frame -> just use the full frame


def group_roi(box_hist, W, H):
    """Square region around the people who were close to each other during the window
    (falls back to everybody seen). box_hist: per-frame lists of (x1,y1,x2,y2). None = no people."""
    pts = []
    for boxes in box_hist:
        c = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1]) for b in boxes]
        for i in range(len(c)):
            for j in range(i + 1, len(c)):
                if np.hypot(c[i][0] - c[j][0], c[i][1] - c[j][1]) <= GATE_PAIR_DIST * (c[i][2] + c[j][2]) / 2:
                    pts += [boxes[i], boxes[j]]
    if not pts:
        pts = [b for boxes in box_hist for b in boxes]
    if not pts:
        return None
    a = np.array(pts, dtype=np.float32)
    x1, y1, x2, y2 = a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max()
    side = max(x2 - x1, y2 - y1) * (1 + 2 * CROP_PAD)
    side = min(side, W, H)
    if side * side > CROP_MAX_AREA * W * H:
        return None
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1 = int(np.clip(cx - side / 2, 0, W - side))
    y1 = int(np.clip(cy - side / 2, 0, H - side))
    return x1, y1, x1 + int(side), y1 + int(side)


class FightDetector:
    """mode: 'full' = whole frame (as trained), 'crop' = square around the interacting group,
    'max' = higher of the two. Both are computed and logged when crop or max is used."""

    def __init__(self, predict_fn, fps, gate=False, mode="full", window_s=FIGHT_WINDOW_SECONDS):
        self.predict = predict_fn
        win = int(round(window_s * fps))
        self.buf = deque(maxlen=win)
        self.close = deque(maxlen=win)
        self.mode = mode
        self.mid = deque(maxlen=win)            # crop mode: medium-res clean frames
        self.boxes = deque(maxlen=win)          # crop mode: person boxes, in mid-res coords
        self.scale = None
        self.gate = gate
        self.min_frames = max(FIGHT_NUM_FRAMES, int(win * 0.5))
        self.every = max(1, int(round(FIGHT_CHECK_EVERY_SECONDS * fps)))
        self.prob, self.streak, self.active = 0.0, 0, False
        self.checks = []          # (frame, prob, close_frac, prob_full, prob_crop) for offline tuning

    def _crop_prob(self):
        h, w = self.mid[0].shape[:2]
        roi = group_roi(list(self.boxes), w, h)
        if roi is None:
            return None
        x1, y1, x2, y2 = roi
        crops = [cv2.resize(f[y1:y2, x1:x2], (FIGHT_SIZE, FIGHT_SIZE)) for f in self.mid]
        return self.predict(crops)

    def update(self, frame_bgr, idx, person_boxes=()):
        """frame_bgr must be the CLEAN frame (no drawings). returns (prob, active, started, ended)"""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.buf.append(cv2.resize(rgb, (FIGHT_SIZE, FIGHT_SIZE)))
        self.close.append(people_close(person_boxes))
        if self.mode != "full":
            if self.scale is None:
                self.scale = min(1.0, CROP_STORE_W / rgb.shape[1])
            s = self.scale
            self.mid.append(cv2.resize(rgb, (0, 0), fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb)
            self.boxes.append([tuple(v * s for v in b) for b in person_boxes])
        started = ended = False
        if len(self.buf) >= self.min_frames and idx % self.every == 0:
            p_full = self.predict(list(self.buf))
            p_crop = self._crop_prob() if self.mode != "full" else None
            if self.mode == "crop":
                self.prob = p_crop if p_crop is not None else p_full
            elif self.mode == "max":
                self.prob = max(p_full, p_crop) if p_crop is not None else p_full
            else:
                self.prob = p_full
            self.checks.append((idx, self.prob, float(np.mean(self.close)), p_full,
                                p_crop if p_crop is not None else -1.0))
            ok = self.prob >= FIGHT_THRESHOLD
            if self.gate and np.mean(self.close) < GATE_MIN_FRAC and self.prob < GATE_BYPASS_PROB:
                ok = False                      # nobody close to anybody: not a fight
            self.streak = self.streak + 1 if ok else 0
            now = self.streak >= FIGHT_CONSECUTIVE
            started, ended = now and not self.active, self.active and not now
            self.active = now
        return self.prob, self.active, started, ended


# ---------------- bags ----------------
class BagWatcher:
    """A bag is 'unattended' once nobody has been near it AND it has not moved for ABANDON_SECONDS."""

    def __init__(self, fps):
        self.fps, self.bags, self.next_id, self.frame = fps, {}, 0, 0

    def update(self, bag_boxes, person_boxes):
        """returns list of (bag_id, box, is_unattended, seconds_alone)"""
        pcs = [((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in person_boxes]
        out, seen = [], set()
        for box in bag_boxes:
            x1, y1, x2, y2 = box
            c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            bid = None
            for k, b in self.bags.items():
                if k not in seen and np.linalg.norm(c - b["c"]) < STATIONARY_PIXELS * 3:
                    bid = k
                    break
            if bid is None:
                bid, self.next_id = self.next_id, self.next_id + 1
                self.bags[bid] = {"c": c, "still": self.frame, "owner": self.frame}
            seen.add(bid)
            b = self.bags[bid]
            if np.linalg.norm(c - b["c"]) > STATIONARY_PIXELS:
                b["still"] = self.frame
            b["c"] = c
            if any(np.linalg.norm(c - np.array(pc)) < NEARBY_PERSON_PX for pc in pcs):
                b["owner"] = self.frame
            alone = (self.frame - b["owner"]) / self.fps
            still = (self.frame - b["still"]) / self.fps
            out.append((bid, box, alone >= ABANDON_SECONDS and still >= ABANDON_SECONDS, alone))
        for k in [k for k in self.bags if k not in seen]:
            del self.bags[k]
        self.frame += 1
        return out


# ---------------- drawing ----------------
def draw_panel(frame, t, log, fight_prob, any_active):
    H, W = frame.shape[:2]
    if any_active:
        cv2.rectangle(frame, (0, 0), (W - 1, H - 1), RED, max(6, W // 160))
    lines = [(f"t = {fmt_time(t)}", WHITE)]
    recent = log.latest(5)
    lines.append(("ALERT LOG" if recent else "no alerts yet", (200, 200, 200)))
    for at, kind, detail in recent:
        lines.append((f"{fmt_time(at)}  {kind}  {detail}", KIND_COLOR.get(kind, WHITE)))
    scale = max(0.5, W / 1400)
    lh = int(30 * scale) + 6
    pw = int(min(W - 10, 560 * scale))
    ph = lh * len(lines) + 10
    roi = frame[5:5 + ph, 5:5 + pw]
    if roi.size:
        frame[5:5 + ph, 5:5 + pw] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(frame, txt, (12, 5 + lh * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, col, 2 if i else 1)
    cv2.putText(frame, f"fight_prob {fight_prob:.2f}", (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * scale, ORANGE if fight_prob >= FIGHT_THRESHOLD else GREEN, 2)


# ---------------- main per-video routine ----------------
def process_video(path, out_dir, yolo_cls, pose_weights, object_model, fight_predict,
                  use_fall, use_fight, use_bags, imgsz=640, conf=TRACK_CONF,
                  tracker="botsort.yaml", tag="", save_video=True, fall_logic="rule", fight_gate=False,
                  fight_log=False, fight_input="full", fight_window_s=FIGHT_WINDOW_SECONDS):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    stem = os.path.splitext(os.path.basename(path))[0] + (f"_{tag}" if tag else "")
    print(f"\n=== {os.path.basename(path)}  ({fps:.0f} fps) ===", flush=True)

    fall = None
    if use_fall:
        fall = FallEvent(fps=fps) if fall_logic == "event" else FallRule(fps=fps)
    fight = (FightDetector(fight_predict, fps, gate=fight_gate, mode=fight_input, window_s=fight_window_s)
             if use_fight else None)
    bags = BagWatcher(fps) if use_bags else None
    pose = yolo_cls(pose_weights)                       # fresh model = fresh tracker per clip
    log, writer, alerted_bags, n = AlertLog(), None, set(), 0
    os.makedirs(out_dir, exist_ok=True)
    out_mp4 = os.path.join(out_dir, stem + "_alerts.mp4")

    stream = pose.track(source=path, tracker=tracker, persist=True, conf=conf, imgsz=imgsz,
                        classes=[0], stream=True, verbose=False)
    t0 = time.perf_counter()
    for idx, r in enumerate(stream):
        n = idx + 1
        clean = r.orig_img                       # untouched frame for the fight model
        frame = clean.copy()                     # this one gets drawn on
        H, W = frame.shape[:2]
        t = idx / fps
        person_boxes, any_active = [], False

        if r.boxes is not None and r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)
            boxes = r.boxes.xyxy.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else None
            kconf = None
            if r.keypoints is not None and getattr(r.keypoints, "conf", None) is not None:
                kconf = r.keypoints.conf.cpu().numpy()
            for i, tid in enumerate(ids):
                x1, y1, x2, y2 = boxes[i].astype(int)
                person_boxes.append((x1, y1, x2, y2))
                color, label = GREEN, f"ID:{tid}"
                if fall is not None:
                    kp = kxy[i] if kxy is not None and i < len(kxy) else np.zeros((17, 2), np.float32)
                    kc = kconf[i] if kconf is not None and i < len(kconf) else None
                    if kc is None:
                        kc = np.ones(17, np.float32)
                    alert, new_alert, score, why = fall.update(tid, boxes[i], kp, kc, idx, (W, H))
                    ang, ar, _ = fall.debug.get(tid, (float("nan"), 0.0, 0.0))
                    if alert:
                        color, label, any_active = RED, f"ID:{tid} FALL", True
                    if new_alert:
                        log.add(t, "FALL", f"ID:{tid}  {why}")
                    cv2.putText(frame, f"ang {ang:.0f} ar {ar:.2f} s {score:.2f}", (x1, min(y2 + 22, H - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, label, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if fall is not None:
            fall.prune(idx)

        fight_prob = 0.0
        if fight is not None:
            fight_prob, active, started, ended = fight.update(clean, idx, person_boxes)
            if started:
                log.add(t, "FIGHT", f"p={fight_prob:.2f}")
            if ended:
                print(f"  {fmt_time(t)}   (fight alarm cleared)", flush=True)
            if active:
                any_active = True
                cv2.rectangle(frame, (0, 0), (W - 1, H - 1), ORANGE, max(10, W // 100))
                cv2.putText(frame, "FIGHT DETECTED", (W // 2 - int(150 * max(0.5, W / 1400)), 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2 * max(0.5, W / 1400), ORANGE, 3)

        if bags is not None:
            res = object_model(frame, conf=BAG_CONF, verbose=False)[0]
            bag_boxes = []
            if res.boxes is not None:
                for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                    if int(c) in BAG_CLASSES:
                        bag_boxes.append(tuple(b))
            for bid, (bx1, by1, bx2, by2), unattended, alone in bags.update(bag_boxes, person_boxes):
                bx1, by1, bx2, by2 = int(bx1), int(by1), int(bx2), int(by2)
                col = RED if unattended else YELLOW
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), col, 2)
                cv2.putText(frame, f"UNATTENDED BAG {alone:.0f}s" if unattended else f"bag {alone:.0f}s",
                            (bx1, max(by1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                if unattended:
                    any_active = True
                    if bid not in alerted_bags:
                        alerted_bags.add(bid)
                        log.add(t, "BAG", f"bag#{bid} alone {alone:.0f}s")

        draw_panel(frame, t, log, fight_prob, any_active)
        if save_video:
            if writer is None:
                writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            writer.write(frame)

    if writer is not None:
        writer.release()
    log.save_csv(os.path.join(out_dir, stem + "_alerts.csv"))
    if fight is not None and fight_log:
        with open(os.path.join(out_dir, stem + "_fightchecks.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t", "prob", "close_frac", "buf_len", "prob_full", "prob_crop"])
            for fr, pr, cf, pf, pc in fight.checks:
                w.writerow([fr, f"{fr / fps:.2f}", f"{pr:.4f}", f"{cf:.3f}", min(fr + 1, fight.buf.maxlen),
                            f"{pf:.4f}", f"{pc:.4f}"])
    proc_fps = n / max(time.perf_counter() - t0, 1e-6)
    if not log.items:
        print("  (no alarms in this video)")
    print(f"  processing speed: {proc_fps:.1f} fps")
    if save_video:
        print(f"  -> {out_mp4}")
    return {"name": os.path.basename(path), "seconds": n / fps, "counts": log.counts(),
            "proc_fps": proc_fps}


def list_videos(p):
    if os.path.isdir(p):
        return [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.lower().endswith(VIDEO_EXT)]
    return [p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="a video file, or a folder of videos")
    ap.add_argument("--out", default=DEFAULT_OUT_DIR)
    ap.add_argument("--no-fall", action="store_true")
    ap.add_argument("--no-fight", action="store_true")
    ap.add_argument("--no-bags", action="store_true")
    ap.add_argument("--pose", default="yolov8n-pose.pt", help="pose weights (e.g. yolo11m-pose.pt)")
    ap.add_argument("--imgsz", type=int, default=640, help="inference size; 960-1280 helps small CCTV people")
    ap.add_argument("--conf", type=float, default=TRACK_CONF, help="person detection confidence")
    ap.add_argument("--tracker", default="botsort.yaml", help="tracker yaml (see configs/botsort_cctv.yaml)")
    ap.add_argument("--tag", default="", help="suffix for output names, to compare settings")
    ap.add_argument("--no-video", action="store_true", help="only write the alert CSV (faster)")
    ap.add_argument("--fall-logic", choices=["rule", "event"], default="rule",
                    help="rule = old torso-flat rule, event = drop-then-stay-low (v3)")
    ap.add_argument("--fight-log", action="store_true",
                    help="also write <clip>_fightchecks.csv (prob + people-close share per check)")
    ap.add_argument("--fight-model", default="fight_r2plus1d.pt", help="fight weights in models/")
    ap.add_argument("--fight-input", choices=["full", "crop", "max"], default="full",
                    help="fight model input: whole frame, square crop around the interacting group, or max of both")
    ap.add_argument("--fight-gate", action="store_true",
                    help="fight alert only if 2+ people were close together (unless the model is very sure)")
    a = ap.parse_args()

    from ultralytics import YOLO
    pose_weights = find_weights(a.pose)
    print(f"pose={pose_weights}  imgsz={a.imgsz}  conf={a.conf}  tracker={a.tracker}  tag={a.tag or '-'}")
    object_model = YOLO(find_weights("yolov8n.pt")) if not a.no_bags else None
    fight_path = find_weights(a.fight_model)
    fight_predict = make_fight_predictor(fight_path) if not a.no_fight else None
    fight_win = fight_window_seconds(fight_path)
    if not a.no_fight:
        print(f"fight model={fight_path}  window={fight_win:.2f}s  input={a.fight_input}  gate={a.fight_gate}")

    results = [process_video(p, a.out, YOLO, pose_weights, object_model, fight_predict,
                             not a.no_fall, not a.no_fight, not a.no_bags, a.imgsz, a.conf,
                             a.tracker, a.tag, not a.no_video, a.fall_logic, a.fight_gate, a.fight_log, a.fight_input, fight_win)
               for p in list_videos(a.video)]
    if len(results) > 1:
        print("\n=== SUMMARY ===")
        for r in results:
            c = ", ".join(f"{k}={v}" for k, v in r["counts"].items()) or "no alarms"
            print(f"{r['name'][:40]:<42}{r['seconds']:>6.1f}s  {r['proc_fps']:>5.1f}fps   {c}")


if __name__ == "__main__":
    main()