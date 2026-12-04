r"""
CampusGuard v3 - retrain the R(2+1)D-18 fight model for CCTV.

Changes vs train_fight.py
  * denser frames: 16-frame windows at ~8 fps (stride 1 = 2 s, stride 2 = 4 s) instead of
    16 frames smeared over 5 s; random window position = temporal augmentation
  * CCTV augmentation: random zoom-out/zoom-in (small far-away people and close crops),
    grayscale (night IR cameras), blur + noise (cheap cameras, compression), brightness/contrast
  * honest validation: checkpoint chosen on 10% of TRAIN videos (split by source video id),
    RWF val is left untouched as the test set
  * label smoothing, 12 epochs, cosine LR
Saves models/fight_r2plus1d_v3_s<stride>.pt + _config.json (read by run_video.py --fight-model).

  python modules\fight\train_fight_v3.py --stride 2
"""

import os
import re
import json
import glob
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(REPO, "data", "rwf_cache_v3")
CACHE_FPS = 8.0            # 40 frames over a 5 s clip
T = 16
SIZE, CROP = 128, 112
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)


def source_id(path):
    """RWF names are <video>_<n>.npy: keep all segments of one source video on one side."""
    return re.sub(r"_\d+$", "", os.path.splitext(os.path.basename(path))[0])


def list_split(split):
    items = []
    for label, cls in ((0, "NonFight"), (1, "Fight")):
        items += [(p, label) for p in glob.glob(os.path.join(CACHE, split, cls, "*.npy"))]
    return items


class Clips(Dataset):
    def __init__(self, items, stride, train):
        self.items, self.stride, self.train = items, stride, train

    def __len__(self):
        return len(self.items)

    def _window(self, clip, start):
        idx = start + np.arange(T) * self.stride
        idx = np.clip(idx, 0, len(clip) - 1)
        return clip[idx]

    def __getitem__(self, i):
        path, label = self.items[i]
        clip = np.load(path)                                  # (40,128,128,3)
        span = (T - 1) * self.stride + 1
        if self.train:
            start = random.randint(0, max(0, len(clip) - span))
        else:
            start = max(0, (len(clip) - span) // 2)
        x = torch.from_numpy(self._window(clip, start)).float() / 255.0   # (T,H,W,C)
        x = x.permute(3, 0, 1, 2)                                         # (C,T,H,W)
        if self.train:
            x = augment(x)
        else:
            o = (SIZE - CROP) // 2
            x = x[:, :, o:o + CROP, o:o + CROP]
        return (x - MEAN) / STD, label


def augment(x):
    C, Tn, H, W = x.shape
    # zoom: crop a random square of 50-100% of the frame (close-up), or pad (far away)
    if random.random() < 0.8:
        s = int(H * random.uniform(0.5, 1.0))
        t0, l0 = random.randint(0, H - s), random.randint(0, W - s)
        x = x[:, :, t0:t0 + s, l0:l0 + s]
    else:
        pad = int(H * random.uniform(0.1, 0.4))
        x = F.pad(x, (pad, pad, pad, pad), value=float(random.uniform(0, 0.5)))
    x = F.interpolate(x.permute(1, 0, 2, 3), size=(CROP, CROP), mode="bilinear",
                      align_corners=False).permute(1, 0, 2, 3)
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    if random.random() < 0.2:                                   # night / IR camera
        g = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)
        x = g.repeat(3, 1, 1, 1)
    b, c = random.uniform(-0.2, 0.2), random.uniform(0.7, 1.3)
    x = (x - 0.5) * c + 0.5 + b
    if random.random() < 0.2:                                   # blur (cheap lens / compression)
        k = torch.tensor([1., 2., 1.]) / 4
        k2 = (k[:, None] * k[None, :]).view(1, 1, 3, 3).repeat(C, 1, 1, 1)
        x = F.conv2d(x.permute(1, 0, 2, 3), k2, padding=1, groups=C).permute(1, 0, 2, 3)
    if random.random() < 0.2:
        x = x + torch.randn_like(x) * random.uniform(0.01, 0.05)
    return x.clamp(0, 1)


def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                out = model(xb.to(device)).float()
            probs.append(torch.softmax(out, 1)[:, 1].cpu())
            labels.append(yb)
    p, y = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    pred = p >= 0.5
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    return float((pred == y).mean()), prec, rec, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=2, help="1 = 2 s window, 2 = 4 s window (at 8 fps)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_all = list_split("train")
    srcs = sorted({source_id(p) for p, _ in train_all})
    rng = random.Random(a.seed)
    hold = set(rng.sample(srcs, k=max(1, len(srcs) // 10)))
    tr = [it for it in train_all if source_id(it[0]) not in hold]
    sel = [it for it in train_all if source_id(it[0]) in hold]
    test = list_split("val")
    print(f"train {len(tr)} | select {len(sel)} (held-out train videos) | test (RWF val) {len(test)} | "
          f"window {(T - 1) * a.stride / CACHE_FPS + 1 / CACHE_FPS:.1f}s", flush=True)

    dl = lambda items, train: DataLoader(Clips(items, a.stride, train), batch_size=a.batch,
                                         shuffle=train, num_workers=0, drop_last=train)
    tr_dl, sel_dl, test_dl = dl(tr, True), dl(sel, False), dl(test, False)

    model = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    out_path = os.path.join(REPO, "models", f"fight_r2plus1d_v3_s{a.stride}.pt")
    best = -1
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for xb, yb in tr_dl:
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                loss = crit(model(xb.to(device)), yb.to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        acc, p, r, f1 = evaluate(model, sel_dl, device)
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / len(tr_dl):.4f} | select acc {acc:.3f} "
              f"P {p:.3f} R {r:.3f} F1 {f1:.3f}", flush=True)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), out_path)
            print(f"  -> saved {out_path}", flush=True)

    model.load_state_dict(torch.load(out_path, map_location=device))
    acc, p, r, f1 = evaluate(model, test_dl, device)
    print(f"\nTEST (RWF val, never used for selection): acc {acc:.3f} P {p:.3f} R {r:.3f} F1 {f1:.3f}")
    cfg = {"num_frames": T, "stride": a.stride, "cache_fps": CACHE_FPS,
           "window_s": round(((T - 1) * a.stride + 1) / CACHE_FPS, 3),
           "select_f1": round(best, 4), "test_rwf_val": {"acc": acc, "precision": p, "recall": r, "f1": f1}}
    with open(out_path.replace(".pt", "_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
