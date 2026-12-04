r"""
CampusGuard Vision - score run_video.py alerts against ground-truth labels.

Usage (repo root, campusguard env active):
  1) run the pipeline, e.g.
       python run_video.py --video D:\clips\ur\falls --no-bags --no-video --tag base
  2) score it:
       python evaluate_events.py --labels configs\labels_ur.csv --tag base --videos D:\clips\ur
     compare several settings side by side:
       python evaluate_events.py --labels configs\labels_ur.csv --tag base,m960 --videos D:\clips\ur

Labels CSV (one row per event; header required):
  clip,type,start_s,end_s
  fall-02,FALL,3.10,4.10          event with a known time window
  my_cctv_07,FIGHT,,              event somewhere in the clip (no times known)
  adl-04,NONE,,                   clip with no events (counts for false alarms)
clip = file name without extension. type = FALL | FIGHT | BAG | NONE.
Only clips listed in the labels file are scored.

An alert of type T "hits" an event of type T if its time is inside
[start - BEFORE_S, end + AFTER_S]. Every other alert of a scored type is a false alarm.

Reported per type:
  recall          = events hit / events
  delay           = mean (first hit time - event start), seconds
  false alarms    = count, per hour of scored footage, and clips with >= 1
"""

import os
import csv
import argparse
from collections import defaultdict

import cv2

BEFORE_S = 1.0     # alert may fire slightly before the labelled start
AFTER_S = 3.0      # fall alerts fire after the person is down; allow a little lag
TYPES = ("FALL", "FIGHT", "BAG")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


def load_labels(path):
    events, clips = defaultdict(list), []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            clip = row["clip"].strip()
            if not clip or clip.startswith("#"):
                continue
            if clip not in clips:
                clips.append(clip)
            typ = row["type"].strip().upper()
            if typ == "NONE":
                continue
            s = row.get("start_s", "").strip()
            e = row.get("end_s", "").strip()
            events[clip].append({"type": typ,
                                 "start": float(s) if s else None,
                                 "end": float(e) if e else None})
    return clips, events


def load_alerts(alerts_dir, clip, tag):
    name = f"{clip}_{tag}_alerts.csv" if tag else f"{clip}_alerts.csv"
    path = os.path.join(alerts_dir, name)
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return [(float(r["time_s"]), r["type"].upper()) for r in csv.DictReader(f)]


def clip_durations(video_dirs):
    out = {}
    for d in video_dirs:
        for root, _, files in os.walk(d):
            for fn in files:
                if fn.lower().endswith(VIDEO_EXT):
                    cap = cv2.VideoCapture(os.path.join(root, fn))
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                    cap.release()
                    out[os.path.splitext(fn)[0]] = n / fps
    return out


def hits(alert_t, ev):
    if ev["start"] is None:                 # whole-clip label
        return True
    end = ev["end"] if ev["end"] is not None else ev["start"]
    return ev["start"] - BEFORE_S <= alert_t <= end + AFTER_S


def score(clips, events, alerts_dir, tag, durations, verbose):
    stats = {t: {"events": 0, "hit": 0, "delays": [], "fa": 0, "fa_clips": 0} for t in TYPES}
    missing, total_s, per_clip = [], 0.0, []

    for clip in clips:
        alerts = load_alerts(alerts_dir, clip, tag)
        if alerts is None:
            missing.append(clip)
            continue
        total_s += durations.get(clip, 0.0)
        evs = events.get(clip, [])
        notes = []
        for typ in TYPES:
            t_alerts = sorted(t for t, k in alerts if k == typ)
            t_events = [e for e in evs if e["type"] == typ]
            used = set()
            for ev in t_events:
                stats[typ]["events"] += 1
                matched = [i for i, t in enumerate(t_alerts) if hits(t, ev)]
                if matched:
                    stats[typ]["hit"] += 1
                    used.update(matched)
                    if ev["start"] is not None:
                        stats[typ]["delays"].append(t_alerts[matched[0]] - ev["start"])
                    notes.append(f"{typ} hit @{t_alerts[matched[0]]:.1f}s")
                else:
                    when = f" ({ev['start']:.1f}-{ev['end']:.1f}s)" if ev["start"] is not None else ""
                    notes.append(f"{typ} MISSED{when}")
            fa = [t for i, t in enumerate(t_alerts) if i not in used]
            if fa:
                stats[typ]["fa"] += len(fa)
                stats[typ]["fa_clips"] += 1
                notes.append(f"{typ} false alarm @" + ",".join(f"{t:.1f}s" for t in fa))
        per_clip.append((clip, notes))

    if verbose:
        for clip, notes in per_clip:
            if notes:
                print(f"  {clip:<28} " + " | ".join(notes))
    return stats, total_s, missing, len(clips) - len(missing)


def print_summary(tag, stats, total_s, missing, n_scored):
    hours = total_s / 3600.0
    print(f"\n=== tag: {tag or '(none)'} | {n_scored} clips scored, "
          f"{total_s / 60:.1f} min of footage ===")
    print(f"{'type':<6} {'recall':>14} {'mean delay':>11} {'false alarms':>13} {'FA/hour':>8} {'FA clips':>9}")
    for typ in TYPES:
        s = stats[typ]
        if s["events"] == 0 and s["fa"] == 0:
            continue
        rec = f"{s['hit']}/{s['events']}" + (f" ({100 * s['hit'] / s['events']:.0f}%)" if s["events"] else "")
        delay = f"{sum(s['delays']) / len(s['delays']):+.1f}s" if s["delays"] else "-"
        fah = f"{s['fa'] / hours:.1f}" if hours > 0 else "?"
        print(f"{typ:<6} {rec:>14} {delay:>11} {s['fa']:>13} {fah:>8} {s['fa_clips']:>9}")
    if missing:
        print(f"  [!] no alert CSV for {len(missing)} labelled clips (not run with this tag?): "
              + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--alerts_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "out"))
    ap.add_argument("--tag", default="", help="run_video.py --tag value; comma-separate to compare")
    ap.add_argument("--videos", default="", help="folder(s) with the clips, comma-separated (for FA/hour)")
    ap.add_argument("-q", "--quiet", action="store_true", help="summary only, no per-clip lines")
    a = ap.parse_args()

    clips, events = load_labels(a.labels)
    durations = clip_durations([d for d in a.videos.split(",") if d]) if a.videos else {}
    for tag in a.tag.split(","):
        tag = tag.strip()
        print(f"\n--- per clip (tag: {tag or '(none)'}) ---" if not a.quiet else "", end="")
        print()
        res = score(clips, events, a.alerts_dir, tag, durations, not a.quiet)
        print_summary(tag, *res)


if __name__ == "__main__":
    main()
