r"""
Replay data/trace/*.csv (from tools/trace_signals.py) through FallEvent and score it.
Seconds per run, so parameters can be tried without re-running the GPU pipeline.

  python tools\tune_fall.py                                 (defaults, per-clip lines)
  python tools\tune_fall.py --set drop_frac=0.35 confirm_s=1.5
  python tools\tune_fall.py --grid drop_frac=0.25,0.3,0.35 low_h_frac=0.55,0.6,0.65
"""

import os
import sys
import csv
import glob
import argparse
import itertools
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "modules", "fall"))
sys.path.insert(0, REPO)
from fall_event import FallEvent  # noqa: E402
from evaluate_events import load_labels, hits  # noqa: E402

FPS = 30.0


def load_trace(path):
    by_frame = defaultdict(list)
    last, fps = 0, FPS
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            fr = int(r["frame"])
            ang = float(r["torso_ang"]) if r["torso_ang"] else np.nan
            box = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
            by_frame[fr].append((int(r["id"]), box, ang))
            last = max(last, fr)
            if fr > 0 and float(r["t"]) > 0:
                fps = fr / float(r["t"])
    return by_frame, last, round(fps, 2)


def run_clip(trace, params):
    by_frame, last, fps = trace
    det = FallEvent(fps=fps, **params)
    alerts = []
    for fr in range(last + 1):
        for tid, box, ang in by_frame.get(fr, []):
            _, new, _, _ = det.update_signals(tid, box, ang, fr)
            if new:
                alerts.append(fr / fps)
        det.prune(fr)
    return alerts


def score(traces, labels, params, verbose=False):
    clips, events = labels
    ev_n = hit = fa = fa_clips = 0
    lines = []
    for clip in clips:
        if clip not in traces:
            continue
        al = run_clip(traces[clip], params)
        evs = [e for e in events.get(clip, []) if e["type"] == "FALL"]
        used = set()
        note = []
        for ev in evs:
            ev_n += 1
            m = [i for i, t in enumerate(al) if hits(t, ev)]
            if m:
                hit += 1
                used.update(m)
                note.append(f"hit @{al[m[0]]:.1f}s")
            else:
                note.append("MISSED")
        extra = [t for i, t in enumerate(al) if i not in used]
        if extra:
            fa += len(extra)
            fa_clips += 1
            note.append("FA @" + ",".join(f"{t:.1f}" for t in extra))
        if verbose and (extra or evs):
            lines.append(f"  {clip:<16} " + " | ".join(note))
    return ev_n, hit, fa, fa_clips, lines


def parse_kv(items, many=False):
    out = {}
    for it in items or []:
        k, v = it.split("=")
        vals = [float(x) for x in v.split(",")]
        out[k] = vals if many else vals[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(REPO, "configs", "labels_ur.csv"),
                    help="comma-separated label files")
    ap.add_argument("--set", nargs="*")
    ap.add_argument("--grid", nargs="*")
    ap.add_argument("--fa_weight", type=float, default=0.0, help="rank by recall - w * false alarms")
    a = ap.parse_args()

    traces = {os.path.splitext(os.path.basename(p))[0]: load_trace(p)
              for p in glob.glob(os.path.join(REPO, "data", "trace", "*.csv"))}
    all_clips, all_events = [], {}
    for lp in a.labels.split(","):
        c, e = load_labels(lp)
        all_clips += c
        all_events.update(e)
    labels = (all_clips, all_events)
    base = parse_kv(a.set)

    if a.grid:
        grid = parse_kv(a.grid, many=True)
        keys = list(grid)
        rows = []
        for combo in itertools.product(*[grid[k] for k in keys]):
            params = dict(base, **dict(zip(keys, combo)))
            ev_n, hit, fa, fac, _ = score(traces, labels, params)
            rows.append((hit, -fa, combo, ev_n, fa, fac))
        rows.sort(key=lambda r: (r[0] + a.fa_weight * r[1], r[0]), reverse=True)
        print("  ".join(keys) + "   | recall   FA  FA-clips")
        for hit, _, combo, ev_n, fa, fac in rows[:15]:
            print("  ".join(f"{v:g}" for v in combo) + f"   | {hit}/{ev_n}  {fa:>4}  {fac:>4}")
        return

    ev_n, hit, fa, fac, lines = score(traces, labels, base, verbose=True)
    print("\n".join(lines))
    print(f"\nFALL recall {hit}/{ev_n} | false alarms {fa} on {fac} clips | params: {base or 'defaults'}")


if __name__ == "__main__":
    main()
