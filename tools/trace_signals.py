r"""
Dump per-person, per-frame fall signals for a few clips (diagnostics only).

  python tools\trace_signals.py --pose models\yolo11m-pose.pt --imgsz 960 D:\clips\ur\falls\fall-13.mp4 ...

Writes data/trace/<clip>.csv with: frame,t,id,x1,y1,x2,y2,h,w,ar,hip_y,sh_y,torso_ang,vis
"""

import os
import sys
import csv
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KP_CONF = 0.25


def mid(xy, c, a, b):
    if c[a] >= KP_CONF and c[b] >= KP_CONF:
        return (xy[a] + xy[b]) / 2
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--pose", default=os.path.join(REPO, "models", "yolo11m-pose.pt"))
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tracker", default=os.path.join(REPO, "configs", "botsort_cctv.yaml"))
    a = ap.parse_args()
    out_dir = os.path.join(REPO, "data", "trace")
    os.makedirs(out_dir, exist_ok=True)

    for v in a.videos:
        model = YOLO(a.pose)
        stem = os.path.splitext(os.path.basename(v))[0]
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        rows = []
        for f, r in enumerate(model.track(source=v, tracker=a.tracker, persist=True, conf=a.conf,
                                          imgsz=a.imgsz, classes=[0], stream=True, verbose=False)):
            if r.boxes is None or r.boxes.id is None:
                continue
            ids = r.boxes.id.cpu().numpy().astype(int)
            boxes = r.boxes.xyxy.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy()
            kc = r.keypoints.conf.cpu().numpy()
            for i, tid in enumerate(ids):
                x1, y1, x2, y2 = boxes[i]
                h, w = y2 - y1, x2 - x1
                s, hp = mid(kxy[i], kc[i], 5, 6), mid(kxy[i], kc[i], 11, 12)
                ang = np.nan
                if s is not None and hp is not None:
                    ang = np.degrees(np.arctan2(abs(s[0] - hp[0]), abs(s[1] - hp[1]) + 1e-6))
                rows.append([f, round(f / fps, 4), tid, *np.round([x1, y1, x2, y2, h, w], 1), round(w / max(h, 1), 2),
                             round(hp[1], 1) if hp is not None else "", round(s[1], 1) if s is not None else "",
                             round(ang, 1) if not np.isnan(ang) else "", int((kc[i] >= KP_CONF).sum())])
        p = os.path.join(out_dir, stem + ".csv")
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "t", "id", "x1", "y1", "x2", "y2", "h", "w", "ar", "hip_y", "sh_y", "torso_ang", "vis"])
            w.writerows(rows)
        print(f"{stem}: {len(rows)} rows -> {p}", flush=True)


if __name__ == "__main__":
    main()
