r"""
CampusGuard Vision - event-based fall detector (v3).

A fall is an EVENT, not a pose:
    1. UPRIGHT   the person was seen standing (gives their own standing height H)
    2. DROP      either
                 a) the top of their box falls >= drop_frac * H within drop_window_s, and within
                    arm_s after that they look "low" (wide box / flat torso / short box), or
                 b) the top falls a LOT (>= big_drop_frac * H) within drop_window_s - this is the
                    fall toward/away from the camera, where the body is foreshortened and the box
                    never gets wide
    3. STAY LOW  for confirm_s they stay low, or their head stays >= down_frac * H below
                 where it was while standing (no getting straight back up)
-> alert.

Everything is measured relative to the person's OWN standing height, so it works for
near/far people and for falls toward or away from the camera (where the torso never
looks flat in the image).

ID switches: right after a fall the tracker often loses the person and starts a new ID
for the lying body. When a track disappears while dropping, its state is parked for
handoff_s; a new track that appears close to where it vanished inherits it.

API is the same as FallRule, so it is a drop-in replacement:
    det = FallEvent(fps=30)
    alert, new_alert, score, reason = det.update(track_id, box, kpts_xy, kpts_conf, frame_idx, (W, H))
    det.prune(frame_idx)          # call once per frame, after all update() calls
    det.debug[track_id] -> (torso_angle, aspect_ratio, score)   for drawing
"""

from collections import deque
import numpy as np

KP_CONF = 0.25
L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12

DEFAULTS = dict(
    stand_ar_max=0.75,      # box w/h below this (and torso fairly upright) = "standing" frame
    stand_ang_max=35.0,     # torso angle limit for a standing frame (if torso visible)
    stand_memory_s=3.0,     # standing height = high percentile of standing frames in the last N s
    min_stand_frames=8,     # need this many standing frames before a fall can be detected
    drop_window_s=1.0,      # the drop must happen within this time
                            # (all values tuned on UR + RWF normal + CAUCAFall subjects 1-5)
    drop_frac=0.40,         # top of the box must come down by >= this * standing height
    low_h_frac=0.60,        # "low": box height <= this * standing height ...
    low_ar=0.80,            #        ... and box at least this wide (not just crouching)
    flat_ar=1.00,           # or simply a box wider than tall (lying)
    flat_ang=55.0,          # or torso near horizontal with a reasonably wide box
    flat_ang_ar=0.80,
    arm_s=1.0,              # after a drop, this long to end up "low" (CCTV: landing lags the drop)
    inherit_arm_frac=0.35,  # a new ID taking over a person who vanished after dropping >= this * H
                            # only has to look low (lying bodies often split into new fragment IDs)
    big_drop_frac=0.60,     # path b: a drop this big needs no wide box (falls toward the camera)
    down_frac=0.45,         # "still down": head this far below its standing level
    up_h_frac=0.85,         # back above this height (and head back up) = got up -> cancel
    confirm_s=0.4,          # must stay low this long (tuned; UR clips end ~0.5 s after landing;
                            # on live CCTV 0.5-1.0 s is safer)
    confirm_frac=0.7,       # share of confirm frames that must be "low" (pose flicker)
    handoff_s=1.5,          # how long a vanished dropping track can be inherited
    handoff_dist=1.0,       # new track centre within this * standing height of the old one
    alert_hold_s=3.0,
    cooldown_s=5.0,
)


class _Track:
    def __init__(self):
        self.stand_h = deque()          # (frame, h) of standing frames
        self.top = deque()              # (frame, y1)
        self.H = None                   # standing height reference
        self.state = "idle"             # idle | dropped
        self.drop_frame = -1
        self.armed_until = -1
        self.ref_top = None             # head (box top) level while standing, before the drop
        self.low_flags = []
        self.last_seen = -1
        self.last_box = None
        self.hold_until = -1
        self.cooldown_until = -1
        self.score = 0.0
        self.parked = False


class FallEvent:
    def __init__(self, fps=30.0, **kw):
        self.fps = float(fps) if fps and fps > 1 else 30.0
        p = dict(DEFAULTS)
        p.update(kw)
        self.p = p
        f = self.fps
        self.stand_mem = int(p["stand_memory_s"] * f)
        self.drop_n = int(p["drop_window_s"] * f)
        self.confirm_n = max(3, int(p["confirm_s"] * f))
        self.arm_n = int(p["arm_s"] * f)
        self.handoff_n = int(p["handoff_s"] * f)
        self.hold_n = int(p["alert_hold_s"] * f)
        self.cool_n = int(p["cooldown_s"] * f)
        self.tracks = {}
        self.orphans = []               # (frame_vanished, track_state)
        self.debug = {}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def torso_angle(xy, conf):
        def mid(a, b):
            if conf[a] >= KP_CONF and conf[b] >= KP_CONF:
                return (xy[a] + xy[b]) / 2.0
            return None
        s, h = mid(L_SH, R_SH), mid(L_HIP, R_HIP)
        if s is None or h is None:
            return np.nan
        return float(np.degrees(np.arctan2(abs(s[0] - h[0]), abs(s[1] - h[1]) + 1e-6)))

    def _is_low(self, t, h, ar, ang):
        p = self.p
        if ar >= p["flat_ar"]:
            return True
        if not np.isnan(ang) and ang >= p["flat_ang"] and ar >= p["flat_ang_ar"]:
            return True
        return t.H is not None and h <= p["low_h_frac"] * t.H and ar >= p["low_ar"]

    def _inherit(self, box, frame_idx):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        best, best_d = None, None
        for i, (fv, ot) in enumerate(self.orphans):
            if frame_idx - fv > self.handoff_n or ot.H is None:
                continue
            ox, oy = (ot.last_box[0] + ot.last_box[2]) / 2, (ot.last_box[1] + ot.last_box[3]) / 2
            d = np.hypot(cx - ox, cy - oy)
            if d <= self.p["handoff_dist"] * ot.H and (best_d is None or d < best_d):
                best, best_d = i, d
        if best is None:
            return None
        _, ot = self.orphans.pop(best)
        ot.parked = False
        # the person vanished while dropping and "reappeared" here (often as a fragment of a
        # lying body): treat the drop as seen - it only has to look low to count
        dropped = ot.top and ot.last_box[1] - min(v for _, v in ot.top) >= self.p["inherit_arm_frac"] * ot.H
        if ot.state == "idle" and self.p["inherit_arm_frac"] > 0 and dropped:
            ot.armed_until = frame_idx + self.arm_n
            if ot.ref_top is None and ot.top:
                ot.ref_top = min(v for _, v in ot.top)
        return ot

    # ---------------------------------------------------------------- main API
    def update(self, track_id, box, kpts_xy, kpts_conf, frame_idx, frame_size=None):
        xy = np.asarray(kpts_xy, dtype=float).reshape(17, 2)
        conf = np.ones(17) if kpts_conf is None else np.asarray(kpts_conf, dtype=float).reshape(17)
        ang = self.torso_angle(xy, conf)
        return self.update_signals(track_id, box, ang, frame_idx)

    def update_signals(self, track_id, box, ang, frame_idx):
        """Core logic on (box, torso angle). Also used by the offline tuner."""
        p = self.p
        t = self.tracks.get(track_id)
        if t is None:
            t = self._inherit(box, frame_idx) or _Track()
            self.tracks[track_id] = t
        x1, y1, x2, y2 = [float(v) for v in box]
        h = max(y2 - y1, 1.0)
        ar = (x2 - x1) / h
        t.last_seen, t.last_box = frame_idx, (x1, y1, x2, y2)

        # 1) standing reference height
        upright = ar <= p["stand_ar_max"] and (np.isnan(ang) or ang <= p["stand_ang_max"])
        if upright and t.state == "idle":
            t.stand_h.append((frame_idx, h))
        while t.stand_h and frame_idx - t.stand_h[0][0] > self.stand_mem:
            t.stand_h.popleft()
        if len(t.stand_h) >= p["min_stand_frames"]:
            t.H = float(np.percentile([v for _, v in t.stand_h], 80))

        t.top.append((frame_idx, y1))
        while t.top and frame_idx - t.top[0][0] > self.drop_n:
            t.top.popleft()

        low = self._is_low(t, h, ar, ang)
        new_alert = False
        reason = "ok"

        # 2) DROP
        if t.state == "idle" and t.H is not None and frame_idx > t.cooldown_until:
            highest_top = min(v for _, v in t.top)          # image y grows downward
            drop = y1 - highest_top
            if drop >= p["drop_frac"] * t.H and frame_idx > t.armed_until:
                t.armed_until, t.ref_top = frame_idx + self.arm_n, highest_top
            big = drop >= p["big_drop_frac"] * t.H
            if big or (low and frame_idx <= t.armed_until):
                if big:
                    t.ref_top = highest_top
                t.state, t.drop_frame, t.low_flags = "dropped", frame_idx, []
                reason = "drop"

        # 3) STAY LOW
        if t.state == "dropped":
            head_down = t.ref_top is not None and y1 - t.ref_top >= p["down_frac"] * t.H
            t.low_flags.append(1.0 if (low or head_down) else 0.0)
            t.score = float(np.mean(t.low_flags))
            if (t.H is not None and h >= p["up_h_frac"] * t.H and ar <= p["stand_ar_max"]
                    and not head_down):
                t.state, reason = "idle", "got up"
                t.top.clear()
            elif len(t.low_flags) >= self.confirm_n:
                if t.score >= p["confirm_frac"]:
                    new_alert = True
                    t.hold_until = frame_idx + self.hold_n
                    t.cooldown_until = frame_idx + self.cool_n
                    reason = "fall (drop %.1fs ago)" % ((frame_idx - t.drop_frame) / self.fps)
                t.state, t.armed_until = "idle", -1
                t.top.clear()
        else:
            t.score = 0.0

        alert = frame_idx <= t.hold_until
        if alert and not new_alert:
            reason = "person down"
        self.debug[track_id] = (ang, ar, t.score)
        return alert, new_alert, t.score, reason

    def prune(self, frame_idx, max_age_s=5.0):
        # park tracks that vanished while dropping (or right before), so a new ID can inherit
        for k, t in list(self.tracks.items()):
            gone = frame_idx - t.last_seen
            if gone >= 1 and not t.parked and t.H is not None:
                recent_drop = t.state == "dropped" or (
                    t.top and t.last_box[1] - min(v for _, v in t.top) >= 0.5 * self.p["drop_frac"] * t.H)
                if recent_drop:
                    t.parked = True
                    self.orphans.append((t.last_seen, t))
                    del self.tracks[k]
                    self.debug.pop(k, None)
                    continue
            if gone > int(max_age_s * self.fps):
                del self.tracks[k]
                self.debug.pop(k, None)
        self.orphans = [(f, t) for f, t in self.orphans if frame_idx - f <= self.handoff_n]
