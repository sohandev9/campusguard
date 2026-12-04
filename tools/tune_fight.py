r"""
Replay data/out/*_<tag>_fightchecks.csv (run_video.py --fight-log) with different fight
alert settings and score them at clip level.

  python tools\tune_fight.py --tag flog
  python tools\tune_fight.py --tag flog --grid thr=0.5,0.6,0.7 frac=0,0.2,0.3 fill=0.3,0.5,0.7 consec=1,2,3

A clip counts as "fight" if its labels list a FIGHT event, else as "no fight".
recall  = fight clips with >= 1 alert       FA clips = no-fight clips with >= 1 alert
"""

import os
import csv
import glob
import argparse
import itertools

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = ["labels_rwf_fight.csv", "labels_rwf_normal.csv", "labels_ur.csv", "labels_cauca.csv"]
WINDOW_S = 5.0


def pick(r, source):
    """source: prob (as logged) | full | crop | max"""
    if source == "prob" or "prob_full" not in r:
        return float(r["prob"])
    pf, pc = float(r["prob_full"]), float(r["prob_crop"])
    if source == "full" or pc < 0:
        return pf
    return pc if source == "crop" else max(pf, pc)


def load_checks(tag, source="prob"):
    out = {}
    for p in glob.glob(os.path.join(REPO, "data", "out", f"*_{tag}_fightchecks.csv")):
        clip = os.path.basename(p)[: -len(f"_{tag}_fightchecks.csv")]
        with open(p, newline="") as f:
            out[clip] = [(float(r["t"]), pick(r, source), float(r["close_frac"]), int(r["buf_len"]))
                         for r in csv.DictReader(f)]
    return out


def load_truth():
    truth = {}
    for name in LABELS:
        p = os.path.join(REPO, "configs", name)
        if not os.path.exists(p):
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                truth.setdefault(r["clip"], False)
                if r["type"].strip().upper() == "FIGHT":
                    truth[r["clip"]] = True
    return truth


def fires(checks, thr, frac, fill, consec, fps=30.0):
    need = fill * WINDOW_S * fps
    streak = 0
    for t, prob, cf, blen in checks:
        if blen < need:
            continue
        ok = prob >= thr and cf >= frac
        streak = streak + 1 if ok else 0
        if streak >= consec:
            return t
    return None


def score(checks, truth, thr, frac, fill, consec):
    fp_n = tp_n = hit = fa = 0
    per = []
    for clip, ch in checks.items():
        if clip not in truth:
            continue
        t = fires(ch, thr, frac, fill, consec)
        if truth[clip]:
            tp_n += 1
            hit += t is not None
        else:
            fp_n += 1
            fa += t is not None
        per.append((clip, truth[clip], t))
    return hit, tp_n, fa, fp_n, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="flog")
    ap.add_argument("--grid", nargs="*")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--source", default="prob", choices=["prob", "full", "crop", "max"])
    a = ap.parse_args()
    checks, truth = load_checks(a.tag, a.source), load_truth()
    base = dict(thr=0.5, frac=0.0, fill=0.0, consec=2)   # fill: runtime already waits for half a window
    for kv in a.set:
        k, v = kv.split("=")
        base[k] = float(v)

    if a.grid:
        grid = {kv.split("=")[0]: [float(x) for x in kv.split("=")[1].split(",")] for kv in a.grid}
        keys = list(grid)
        rows = []
        for combo in itertools.product(*[grid[k] for k in keys]):
            p = dict(base, **dict(zip(keys, combo)))
            hit, tp_n, fa, fp_n, _ = score(checks, truth, p["thr"], p["frac"], p["fill"], int(p["consec"]))
            rows.append((hit - 2 * fa, hit, fa, combo, tp_n, fp_n))
        rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
        print("  ".join(keys) + "   | fights caught | false-alarm clips")
        for _, hit, fa, combo, tp_n, fp_n in rows[:15]:
            print("  ".join(f"{v:g}" for v in combo) + f"   | {hit}/{tp_n}  | {fa}/{fp_n}")
        return

    hit, tp_n, fa, fp_n, per = score(checks, truth, base["thr"], base["frac"], base["fill"], int(base["consec"]))
    for clip, is_fight, t in sorted(per):
        if is_fight and t is None:
            print(f"  {clip:<22} fight MISSED")
        elif not is_fight and t is not None:
            print(f"  {clip:<22} false alarm @{t:.1f}s")
    print(f"\nfights caught {hit}/{tp_n} | false-alarm clips {fa}/{fp_n} | {base}")


if __name__ == "__main__":
    main()
