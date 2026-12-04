r"""
CampusGuard v3 - cache RWF-2000 with DENSER frames for fight training.

Old cache: 16 frames spread over the whole 5 s clip (~3 fps) -> fast punches fall between frames.
New cache: 40 frames over the clip (~8 fps). Training then takes 16-frame windows out of these
(2 s at stride 1, 4 s at stride 2), and inference does the same on the live buffer.

  python modules\fight\preprocess_rwf_v3.py
Resumable: already-cached clips are skipped.
"""

import os
import cv2
import numpy as np

RWF_DIR = r"D:\hackathon\campusguard_old\data\RWF-2000"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "data", "rwf_cache_v3")
NUM_FRAMES = 40
SIZE = 128
VIDEO_EXT = (".avi", ".mp4", ".mkv", ".mov")


def load_clip(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    cap.release()
    if len(frames) < 8:
        return None
    idx = np.linspace(0, len(frames) - 1, NUM_FRAMES).astype(int)
    return np.stack([frames[i] for i in idx]).astype(np.uint8)


def main():
    total = 0
    for split in ("train", "val"):
        for cls in ("Fight", "NonFight"):
            src = os.path.join(RWF_DIR, split, cls)
            dst = os.path.join(OUT_DIR, split, cls)
            os.makedirs(dst, exist_ok=True)
            files = sorted(f for f in os.listdir(src) if f.lower().endswith(VIDEO_EXT))
            done = failed = 0
            for n, fn in enumerate(files):
                out = os.path.join(dst, os.path.splitext(fn)[0] + ".npy")
                if not os.path.exists(out):
                    clip = load_clip(os.path.join(src, fn))
                    if clip is None:
                        failed += 1
                        continue
                    np.save(out, clip)
                done += 1
                if (n + 1) % 200 == 0:
                    print(f"  {split}/{cls} {n + 1}/{len(files)}", flush=True)
            print(f"{split}/{cls}: cached {done}, failed {failed}", flush=True)
            total += done
    print(f"Done: {total} clips -> {OUT_DIR}")


if __name__ == "__main__":
    main()
