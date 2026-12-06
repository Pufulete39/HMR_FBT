"""Holds a planted foot still so the pose model's wobble doesn't show on it."""
from __future__ import annotations

import numpy as np


class FootLock:
    """Locks a foot where it stopped and lets go once it really moves, easing back onto the camera."""

    def __init__(self, lock_speed: float = 0.15, unlock_speed: float = 0.35, unlock_radius: float = 0.03, catch_up: float = 0.8):
        self.lock_speed, self.unlock_speed = lock_speed, unlock_speed    # m/s
        self.unlock_radius = unlock_radius    # m the camera's foot may stray from the lock before it lets go
        self.catch_up = catch_up    # share of the gap closed per frame after letting go
        self.reset()

    def reset(self) -> None:
        self._prev: dict[str, np.ndarray] = {}
        self._speed: dict[str, float] = {}
        self._lock: dict[str, np.ndarray] = {}
        self._out: dict[str, np.ndarray] = {}
        self._t: float | None = None

    def __call__(self, trackers: dict[str, np.ndarray], t: float) -> dict[str, np.ndarray]:
        dt = t - self._t if self._t is not None and t > self._t else None
        self._t = t
        if dt is None or dt > 0.25:    # first frame or a long gap: start over
            self._prev.clear(); self._lock.clear(); self._out.clear(); self._speed.clear()
        out = dict(trackers)
        for key in ("left_foot", "right_foot"):
            p = np.asarray(trackers[key], np.float32)
            if key in self._prev:
                inst = float(np.linalg.norm(p - self._prev[key])) / dt
                self._speed[key] = 0.5 * self._speed.get(key, inst) + 0.5 * inst
            self._prev[key] = p.copy()
            speed = self._speed.get(key, 1.0)
            lock = self._lock.get(key)
            if lock is not None and (speed > self.unlock_speed or float(np.linalg.norm(p - lock)) > self.unlock_radius):
                lock = self._lock.pop(key)    # the foot moved: follow the camera again from where it was held
            elif lock is None and speed < self.lock_speed:
                lock = self._lock[key] = self._out.get(key, p).copy()
            if key in self._lock:
                o = self._lock[key]
            else:
                o = self._out.get(key, p)
                o = p if float(np.linalg.norm(p - o)) < 0.005 else o + (p - o) * self.catch_up
            self._out[key] = o.copy()
            out[key] = o
        return out


class LegBoneLock:
    """Locks hip-to-knee and knee-to-foot segment lengths and straightens near-straight legs."""

    def __init__(self, warmup_frames: int = 30) -> None:
        self.warmup_frames = warmup_frames
        self.calibrated = False
        self.reset()

    def reset(self) -> None:
        self._hip_knee: dict[str, float] = {}
        self._shin: dict[str, float] = {}
        self._samples = 0
        self.calibrated = False

    def set_lengths(self, left_hk: float, left_kf: float, right_hk: float, right_kf: float) -> None:
        if left_hk > 0.1 and left_kf > 0.1 and right_hk > 0.1 and right_kf > 0.1:
            self._hip_knee = {"left": float(left_hk), "right": float(right_hk)}
            self._shin = {"left": float(left_kf), "right": float(right_kf)}
            self._samples = self.warmup_frames
            self.calibrated = True

    def __call__(self, trackers: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        hips = np.asarray(trackers["hips"], np.float32)
        out = dict(trackers)

        if not self.calibrated and self._samples < self.warmup_frames:
            k = 1.0 if self._samples == 0 else 0.1
            for side in ("left", "right"):
                knee = np.asarray(trackers[f"{side}_knee"], np.float32)
                foot = np.asarray(trackers[f"{side}_foot"], np.float32)
                d_hk = float(np.linalg.norm(knee - hips))
                d_kf = float(np.linalg.norm(foot - knee))
                if d_hk > 0.1 and d_kf > 0.1:
                    self._hip_knee[side] = d_hk if side not in self._hip_knee else (
                        self._hip_knee[side] + (d_hk - self._hip_knee[side]) * k
                    )
                    self._shin[side] = d_kf if side not in self._shin else (
                        self._shin[side] + (d_kf - self._shin[side]) * k
                    )
            self._samples += 1
            return out

        for side in ("left", "right"):
            if side not in self._hip_knee or side not in self._shin:
                continue
            knee = np.asarray(trackers[f"{side}_knee"], np.float32)
            foot = np.asarray(trackers[f"{side}_foot"], np.float32)
            l_hk = self._hip_knee[side]
            l_kf = self._shin[side]

            # Pull knee onto hip->foot line and recover Z-foreshortening when leg is nearly straight
            v_hf = foot - hips
            d_hf = float(np.linalg.norm(v_hf))
            total = l_hk + l_kf
            if total > 1e-4 and d_hf > 1e-4:
                ratio = d_hf / total
                if ratio > 0.90:
                    alpha = min(1.0, (ratio - 0.90) / 0.06)
                    dir_hf = v_hf / d_hf
                    line_knee = hips + dir_hf * l_hk
                    knee = knee + (line_knee - knee) * alpha
                    # Recover foreshortened leg reach along hip->foot so VRChat IK can straighten fully
                    target_hf = d_hf + (total - d_hf) * (0.65 * alpha)
                    foot = hips + dir_hf * target_hf

            v_hk = knee - hips
            v_kf = foot - knee
            n_hk = float(np.linalg.norm(v_hk))
            n_kf = float(np.linalg.norm(v_kf))
            if n_hk > 1e-4 and n_kf > 1e-4:
                new_knee = hips + (v_hk / n_hk) * l_hk
                new_foot = new_knee + (v_kf / n_kf) * l_kf
                out[f"{side}_knee"] = new_knee.astype(np.float32)
                out[f"{side}_foot"] = new_foot.astype(np.float32)
        return out


class BoneLockCalibrator:
    """3-second standing calibration for LegBoneLock segment lengths."""

    DURATION_SECS = 3.0

    def __init__(self) -> None:
        self._t0: float | None = None
        self._samples: list[tuple[float, float, float, float]] = []

    def update(self, trackers: dict[str, np.ndarray], t: float) -> tuple[str, str]:
        if self._t0 is None:
            self._t0 = t
        hips = np.asarray(trackers["hips"], np.float32)
        lk = np.asarray(trackers["left_knee"], np.float32)
        lf = np.asarray(trackers["left_foot"], np.float32)
        rk = np.asarray(trackers["right_knee"], np.float32)
        rf = np.asarray(trackers["right_foot"], np.float32)
        l_hk = float(np.linalg.norm(lk - hips))
        l_kf = float(np.linalg.norm(lf - lk))
        r_hk = float(np.linalg.norm(rk - hips))
        r_kf = float(np.linalg.norm(rf - rk))
        if l_hk > 0.1 and l_kf > 0.1 and r_hk > 0.1 and r_kf > 0.1:
            self._samples.append((l_hk, l_kf, r_hk, r_kf))

        rem = max(0, int(np.ceil(self.DURATION_SECS - (t - self._t0))))
        if (t - self._t0) < self.DURATION_SECS:
            return "capture", f"Stand straight with legs straight ({rem}s) — measuring bone lengths..."
        return "done", "Bone lock calibration complete"

    def compute(self) -> dict[str, float]:
        if not self._samples:
            return {"left_hk": 0.45, "left_kf": 0.42, "right_hk": 0.45, "right_kf": 0.42}
        arr = np.asarray(self._samples, dtype=np.float64)
        med = np.median(arr, axis=0)
        return {
            "left_hk": round(float(med[0]), 4),
            "left_kf": round(float(med[1]), 4),
            "right_hk": round(float(med[2]), 4),
            "right_kf": round(float(med[3]), 4),
        }
