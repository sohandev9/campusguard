r"""
Build a CAUCAFall test set for evaluate_events.py: copies the 100 .avi clips into one
folder and writes configs/labels_cauca.csv from the per-frame YOLO .txt labels.

  python make_labels_cauca.py --src "D:\hackathon\campusguard_old\data2\Dataset CAUCAFall\CAUCAFall" --dst D:\clips\cauca

CAUCAFall: 10 subjects x 10 activities, fixed elevated camera, 720x480 @ 20 fps.
Per-frame label class 1 = person on the floor, 0 = not.
Fall activities (Fall backwards/forward/left/right/sitting) -> FALL event
    start = first "on floor" frame - LEAD_S (the falling motion before landing)
    end   = first "on floor" frame
Other activities (Hop, Kneel, Pick up object, Sit down, Walk) -> NONE
"""

import os
import csv
import glob
import shutil
import argparse

import cv2

LEAD_S = 1.0


def first_floor_frame(folder):
    txts = sorted(glob.glob(os.path.join(folder, "*.txt")))
    for i, p in enumerate(txts):
        with open(p) as f:
            line = f.readline().strip()
        if line.startswith("1"):
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "labels_cauca.csv"))
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)

    rows = []
    for subj in sorted(os.listdir(a.src)):
        sdir = os.path.join(a.src, subj)
        if not os.path.isdir(sdir):
            continue
        for act in sorted(os.listdir(sdir)):
            adir = os.path.join(sdir, act)
            vids = glob.glob(os.path.join(adir, "*.avi"))
            if not vids:
                continue
            vid = vids[0]
            clip = os.path.splitext(os.path.basename(vid))[0]
            dst = os.path.join(a.dst, os.path.basename(vid))
            if not os.path.exists(dst):
                shutil.copy2(vid, dst)
            if act.lower().startswith("fall"):
                cap = cv2.VideoCapture(vid)
                fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
                cap.release()
                k = first_floor_frame(adir)
                if k is None:
                    print(f"[warn] {clip}: no on-floor frame labelled; whole-clip label")
                    rows.append([clip, "FALL", "", ""])
                else:
                    land = k / fps
                    rows.append([clip, "FALL", f"{max(0.0, land - LEAD_S):.2f}", f"{land:.2f}"])
            else:
                rows.append([clip, "NONE", "", ""])

    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "type", "start_s", "end_s"])
        w.writerows(rows)
    n_fall = sum(r[1] == "FALL" for r in rows)
    print(f"{len(rows)} clips ({n_fall} falls) -> {a.out}; videos in {a.dst}")


if __name__ == "__main__":
    main()
