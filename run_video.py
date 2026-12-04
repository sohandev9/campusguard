r"""
CampusGuard Vision - run the pipeline on videos and SEE / LOG when alarms fire.
All detection logic lives in campusguard_core.py (shared with main.py and the dashboard).

Usage (repo root, campusguard env active):
  python run_video.py --video D:\clips\cauca                       (v3 settings, every video in folder)
  python run_video.py --video clip.mp4 --preset base               (original master behaviour)
  python run_video.py --video D:\clips\x --no-video --tag t1       (CSV only, named for evaluate_events.py)
  python run_video.py --video clip.mp4 --fight-input max --fight-model fight_r2plus1d_v3_s2.pt

For every video, into data\out\ :
  <clip>[_<tag>]_alerts.mp4   annotated video with a live ALERT LOG panel (unless --no-video)
  <clip>[_<tag>]_alerts.csv   every alarm with its time in seconds (scored by evaluate_events.py)
  <clip>[_<tag>]_fightchecks.csv   (with --fight-log) fight score per check, for tools/tune_fight.py
"""

import os
import csv
import time
import argparse

import numpy as np
import cv2

from campusguard_core import Settings, load_models, CampusGuard, KIND_COLOR, WHITE, ORANGE, GREEN, RED, REPO_ROOT

DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "data", "out")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


def fmt_time(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def draw_panel(frame, t, items, fight_prob, any_active, thr):
    H, W = frame.shape[:2]
    if any_active:
        cv2.rectangle(frame, (0, 0), (W - 1, H - 1), RED, max(6, W // 160))
    lines = [(f"t = {fmt_time(t)}", WHITE), ("ALERT LOG" if items else "no alerts yet", (200, 200, 200))]
    for at, kind, detail in items[-5:]:
        lines.append((f"{fmt_time(at)}  {kind}  {detail}", KIND_COLOR.get(kind, WHITE)))
    sc = max(0.5, W / 1400)
    lh, pw = int(30 * sc) + 6, int(min(W - 10, 560 * sc))
    ph = lh * len(lines) + 10
    roi = frame[5:5 + ph, 5:5 + pw]
    if roi.size:
        frame[5:5 + ph, 5:5 + pw] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(frame, txt, (12, 5 + lh * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * sc, col, 2 if i else 1)
    cv2.putText(frame, f"fight_prob {fight_prob:.2f}", (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * sc, ORANGE if fight_prob >= thr else GREEN, 2)


def process_video(path, out_dir, models, s, tag="", save_video=True, fight_log=False):
    stem = os.path.splitext(os.path.basename(path))[0] + (f"_{tag}" if tag else "")
    print(f"\n=== {os.path.basename(path)} ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    out_mp4 = os.path.join(out_dir, stem + "_alerts.mp4")
    eng, items, writer, n = CampusGuard(models, s), [], None, 0
    t0 = time.perf_counter()
    for fr in eng.run(path):
        n = fr.idx + 1
        for ev in fr.events:
            items.append((fr.t, ev.kind, ev.detail))
            print(f"  {fmt_time(fr.t)}   {ev.kind:<6} {ev.detail}", flush=True)
        if save_video:
            draw_panel(fr.frame, fr.t, items, fr.fight_prob, fr.any_active, s.fight_threshold)
            if writer is None:
                H, W = fr.frame.shape[:2]
                writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), eng.fps, (W, H))
            writer.write(fr.frame)
    if writer is not None:
        writer.release()

    with open(os.path.join(out_dir, stem + "_alerts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "type", "detail"])
        for t, k, d in items:
            w.writerow([f"{t:.2f}", k, d])
    if fight_log and eng.fight is not None:
        with open(os.path.join(out_dir, stem + "_fightchecks.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t", "prob", "close_frac", "buf_len", "prob_full", "prob_crop"])
            for fi, pr, cf, pf, pc in eng.fight.checks:
                w.writerow([fi, f"{fi / eng.fps:.2f}", f"{pr:.4f}", f"{cf:.3f}",
                            min(fi + 1, eng.fight.buf.maxlen), f"{pf:.4f}", f"{pc:.4f}"])
    proc_fps = n / max(time.perf_counter() - t0, 1e-6)
    print(("  (no alarms)\n" if not items else "") + f"  processing speed: {proc_fps:.1f} fps", flush=True)
    counts = {}
    for _, k, _ in items:
        counts[k] = counts.get(k, 0) + 1
    return {"name": os.path.basename(path), "seconds": n / eng.fps, "counts": counts, "proc_fps": proc_fps}


def list_videos(p):
    if os.path.isdir(p):
        return [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.lower().endswith(VIDEO_EXT)]
    return [p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="a video file, or a folder of videos")
    ap.add_argument("--out", default=DEFAULT_OUT_DIR)
    ap.add_argument("--preset", default="v3", choices=["v3", "base"])
    ap.add_argument("--tag", default="", help="suffix for output names, to compare settings")
    ap.add_argument("--no-video", action="store_true", help="only write the alert CSV (faster)")
    ap.add_argument("--no-fall", action="store_true")
    ap.add_argument("--no-fight", action="store_true")
    ap.add_argument("--no-bags", action="store_true")
    ap.add_argument("--debug", action="store_true", help="draw per-person fall signals")
    # overrides of the preset
    ap.add_argument("--pose")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--conf", type=float, dest="track_conf")
    ap.add_argument("--tracker")
    ap.add_argument("--fall-logic", choices=["rule", "event"])
    ap.add_argument("--fight-model")
    ap.add_argument("--fight-input", choices=["full", "crop", "max"])
    ap.add_argument("--fight-gate", dest="fight_gate", action="store_true", default=None)
    ap.add_argument("--no-fight-gate", dest="fight_gate", action="store_false")
    ap.add_argument("--fight-log", action="store_true", help="also write <clip>_fightchecks.csv")
    a = ap.parse_args()

    s = Settings.preset(a.preset).update(
        pose_model=a.pose, imgsz=a.imgsz, track_conf=a.track_conf, tracker=a.tracker,
        fall_logic=a.fall_logic, fight_model=a.fight_model, fight_input=a.fight_input, fight_gate=a.fight_gate,
        use_fall=False if a.no_fall else None, use_fight=False if a.no_fight else None,
        use_bags=False if a.no_bags else None, draw_debug=True if a.debug else None)
    models = load_models(s)
    print(f"preset={a.preset} pose={s.pose_model}@{s.imgsz} conf={s.track_conf} tracker={s.tracker} "
          f"fall={s.use_fall and s.fall_logic} fight={s.use_fight and s.fight_model} "
          f"(window {models.fight_window_s:.2f}s, input {s.fight_input}, gate {s.fight_gate}) "
          f"bags={s.use_bags} device={models.device} tag={a.tag or '-'}", flush=True)

    results = [process_video(p, a.out, models, s, a.tag, not a.no_video, a.fight_log) for p in list_videos(a.video)]
    if len(results) > 1:
        print("\n=== SUMMARY ===")
        for r in results:
            c = ", ".join(f"{k}={v}" for k, v in r["counts"].items()) or "no alarms"
            print(f"{r['name'][:40]:<42}{r['seconds']:>6.1f}s  {r['proc_fps']:>5.1f}fps   {c}")


if __name__ == "__main__":
    main()
