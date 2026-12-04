r"""
CampusGuard Vision - Combined Pipeline (single video demo)

Runs tracking + fall + fight + unattended-bag detection on one video and writes an
annotated copy. All logic lives in campusguard_core.py (shared with run_video.py and
the dashboard backend).

Run (repo root, campusguard env active):
  python main.py --video D:\clips\cauca\FallForwardS7.avi
  python main.py --video clip.mp4 --out data\combined_output.mp4 --preset base
"""

import os
import argparse

import cv2

from campusguard_core import Settings, load_models, CampusGuard, REPO_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "data", "combined_output.mp4"))
    ap.add_argument("--preset", default="v3", choices=["v3", "base"])
    a = ap.parse_args()

    s = Settings.preset(a.preset)
    models = load_models(s)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    eng, writer = CampusGuard(models, s), None
    print(f"Processing {a.video} on {models.device} ...")
    for fr in eng.run(a.video):
        for ev in fr.events:
            print(f"  {fr.t:6.1f}s  {ev.kind:<6} {ev.detail}")
        if writer is None:
            H, W = fr.frame.shape[:2]
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), eng.fps, (W, H))
        writer.write(fr.frame)
    if writer is not None:
        writer.release()
    print(f"Done. Output: {a.out}")


if __name__ == "__main__":
    main()
