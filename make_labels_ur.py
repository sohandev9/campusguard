r"""
Build configs/labels_ur.csv for evaluate_events.py from UR Fall's official per-frame labels.

  python make_labels_ur.py --falls_csv D:\hackathon\campusguard\data\data\urfall-cam0-falls.csv ^
                           --clips D:\clips\ur

Fall clips: FALL event from the first to the last frame labelled 0 ("falling"), UR runs at 30 fps.
ADL clips:  NONE (no events).
"""

import os
import csv
import argparse
from collections import defaultdict

FPS = 30.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--falls_csv", required=True)
    ap.add_argument("--clips", required=True, help="folder with falls/ and adl/ subfolders of UR videos")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "labels_ur.csv"))
    a = ap.parse_args()

    falling = defaultdict(list)
    with open(a.falls_csv, newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[2].strip() == "0":
                falling[row[0]].append(int(row[1]))

    rows = []
    for sub, kind in (("falls", "FALL"), ("adl", "NONE")):
        d = os.path.join(a.clips, sub)
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            clip = os.path.splitext(fn)[0]
            if kind == "FALL" and falling.get(clip):
                fr = falling[clip]
                # frame numbers are 1-based
                rows.append([clip, "FALL", f"{(min(fr) - 1) / FPS:.2f}", f"{(max(fr) - 1) / FPS:.2f}"])
            elif kind == "FALL":
                rows.append([clip, "FALL", "", ""])
                print(f"[warn] no frame labels for {clip}; labelled as whole-clip fall")
            else:
                rows.append([clip, "NONE", "", ""])

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "type", "start_s", "end_s"])
        w.writerows(rows)
    print(f"{len(rows)} clips -> {a.out}")


if __name__ == "__main__":
    main()
