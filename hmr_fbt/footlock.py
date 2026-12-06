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
    """Locks hip-to-knee and knee-to-foot segment lengths to prevent HMR pose stretching/shrinking."""

    def __init__(self, warmup_frames: int = 30) -> None:
        self.warmup_frames = warmup_frames
        self.reset()

    def reset(self) -> None:
        self._hip_knee: dict[str, float] = {}
        self._shin: dict[str, float] = {}
        self._samples = 0

    def __call__(self, trackers: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        hips = np.asarray(trackers["hips"], np.float32)
        out = dict(trackers)

        if self._samples < self.warmup_frames:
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
            v_hk = knee - hips
            v_kf = foot - knee
            n_hk = float(np.linalg.norm(v_hk))
            n_kf = float(np.linalg.norm(v_kf))
            if n_hk > 1e-4 and n_kf > 1e-4:
                new_knee = hips + (v_hk / n_hk) * self._hip_knee[side]
                new_foot = new_knee + (v_kf / n_kf) * self._shin[side]
                out[f"{side}_knee"] = new_knee.astype(np.float32)
                out[f"{side}_foot"] = new_foot.astype(np.float32)
        return out
