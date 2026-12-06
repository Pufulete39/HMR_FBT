"""Zero-latency tracker upsampling via speed-adaptive state estimation and analytical projective error decay."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

POS_KEYS: tuple[str, ...] = (
    "head", "chest", "hips",
    "left_elbow", "right_elbow",
    "left_knee", "right_knee",
    "left_foot", "right_foot",
)

_INTERNAL_POS_KEYS: tuple[str, ...] = POS_KEYS + ("eyes",)

# Orthogonal basis pairs that define tracker orientations; re-orthonormalized after blending.
ROT_PAIRS: tuple[tuple[str, str], ...] = (
    ("hips_right", "hips_up"),
    ("left_foot_dir", "left_foot_right"),
    ("right_foot_dir", "right_foot_right"),
)
ROT_SINGLES: tuple[str, ...] = ("chest_right",)

_MAX_VEL = 6.0          # m/s per axis clamp on estimated velocity
_GLITCH_SPEED = 20.0    # m/s implied speed above which a single-frame jump is treated as a lost-keypoint glitch
_MAX_DT = 0.25          # s gap above which filter state resets cleanly


def _alpha(dt: float, cutoff_hz: float) -> float:
    """Frame-rate-independent exponential smoothing factor for a given cutoff frequency."""
    if dt <= 0.0 or cutoff_hz <= 0.0:
        return 0.0
    return 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * dt)


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6 or not np.isfinite(n):
        return fallback.copy()
    return (v / n).astype(np.float32)


def _orthonormalize_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gram-Schmidt re-orthonormalization of two direction vectors."""
    a_n = _normalize(a, np.array([1.0, 0.0, 0.0], np.float32))
    b_ortho = b - float(np.dot(b, a_n)) * a_n
    b_n = _normalize(b_ortho, np.array([0.0, 1.0, 0.0], np.float32))
    return a_n, b_n


class _ErrorDecay:
    """Exact analytical critically-damped spring on the innovation error delta(t).

    By decaying the *error* between the previous output trajectory and the new
    predicted target (rather than filtering the target itself), steady-state
    constant-velocity motion has zero lag while frame boundaries stay C1-continuous.
    """
    __slots__ = ("c1", "c2")

    def __init__(self) -> None:
        self.c1 = np.zeros(3, np.float64)
        self.c2 = np.zeros(3, np.float64)

    def reset(self) -> None:
        self.c1.fill(0.0)
        self.c2.fill(0.0)

    def evaluate(self, dt: float, omega: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (delta_pos, delta_vel) after advancing by dt >= 0."""
        if dt <= 0.0:
            return self.c1.copy(), self.c2 - omega * self.c1
        e = math.exp(-omega * dt)
        pos = (self.c1 + self.c2 * dt) * e
        vel = (self.c2 - omega * (self.c1 + self.c2 * dt)) * e
        return pos, vel

    def reanchor(self, prev_out_pos: np.ndarray, prev_out_vel: np.ndarray,
                 new_target_pos: np.ndarray, new_target_vel: np.ndarray, omega: float) -> None:
        """Set c1, c2 so output position and velocity match prev_out at t_now."""
        err_p = prev_out_pos - new_target_pos
        err_v = prev_out_vel - new_target_vel
        # Never allow initial error velocity to push *away* from the new target (prevents overshoot/rubber-banding).
        away = (err_p * err_v) > 0.0
        err_v = np.where(away, 0.0, np.clip(err_v, -_MAX_VEL, _MAX_VEL))
        self.c1 = err_p.astype(np.float64, copy=True)
        self.c2 = (err_v + omega * err_p).astype(np.float64, copy=True)


class TrackerUpsampler:
    """Upsamples low-rate (e.g. 15-30 Hz) tracker poses to high-rate (60-240 Hz) with zero buffer latency."""

    def __init__(
        self,
        horizon_ms: float = 45.0,
        min_cutoff_hz: float = 2.0,
        speed_slope: float = 2.5,
        blend_hz: float = 10.0,
        vel_deadzone: float = 0.06,
    ) -> None:
        self.horizon_ms = float(horizon_ms)
        self.min_cutoff_hz = float(min_cutoff_hz)
        self.speed_slope = float(speed_slope)
        self.blend_hz = float(blend_hz)
        self.vel_deadzone = float(vel_deadzone)

        self._pos: dict[str, np.ndarray] = {}
        self._vel: dict[str, np.ndarray] = {}
        self._last_meas: dict[str, np.ndarray] = {}
        self._pending_glitch: dict[str, np.ndarray] = {}
        self._err: dict[str, _ErrorDecay] = {}
        self._t_meas: dict[str, float] = {}

        # Rotation vectors: smoothed state + target for smooth blending between camera frames
        self._rot_state: dict[str, np.ndarray] = {}
        self._rot_prev: dict[str, np.ndarray] = {}
        self._rot_t_meas: float | None = None
        self._rot_dt_est: float = 1.0 / 30.0

        self._last_sample_t: dict[str, float] = {}
        self._last_extra: dict[str, np.ndarray] = {}
        self._has_state = False

    def configure(
        self,
        *,
        horizon_ms: float | None = None,
        min_cutoff_hz: float | None = None,
        speed_slope: float | None = None,
        blend_hz: float | None = None,
        vel_deadzone: float | None = None,
    ) -> None:
        if horizon_ms is not None:
            self.horizon_ms = max(0.0, min(120.0, float(horizon_ms)))
        if min_cutoff_hz is not None:
            self.min_cutoff_hz = max(0.3, min(15.0, float(min_cutoff_hz)))
        if speed_slope is not None:
            self.speed_slope = max(0.0, min(10.0, float(speed_slope)))
        if blend_hz is not None:
            self.blend_hz = max(2.0, min(30.0, float(blend_hz)))
        if vel_deadzone is not None:
            self.vel_deadzone = max(0.0, min(0.5, float(vel_deadzone)))

    def reset(self) -> None:
        self._pos.clear()
        self._vel.clear()
        self._last_meas.clear()
        self._pending_glitch.clear()
        self._err.clear()
        self._t_meas.clear()
        self._rot_state.clear()
        self._rot_prev.clear()
        self._rot_t_meas = None
        self._last_sample_t.clear()
        self._last_extra.clear()
        self._has_state = False

    def _target_at(self, key: str, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Projected target (pos, vel) at timestamp t using smooth asymptotic horizon."""
        p = self._pos[key]
        v = self._vel[key]
        horizon_s = max(0.0, self.horizon_ms) / 1000.0
        if horizon_s <= 1e-5:
            return p.copy(), np.zeros(3, np.float64)
        tau = max(0.0, t - self._t_meas[key])
        # Smoothly saturate projection lead at horizon_s so dropped/late frames coast to a stop.
        ratio = tau / horizon_s
        exp_r = math.exp(-ratio)
        tau_eff = horizon_s * (1.0 - exp_r)
        vel_eff = v * exp_r
        return p + v * tau_eff, vel_eff

    def update(self, trackers: dict[str, np.ndarray], t: float) -> None:
        """Ingest a new camera/HMR measurement frame at timestamp t."""
        omega = 2.0 * math.pi * max(2.0, self.blend_hz)

        # Preserve any non-pos/non-rot keys verbatim
        known = set(_INTERNAL_POS_KEYS) | set(ROT_SINGLES) | {k for pair in ROT_PAIRS for k in pair}
        for k, v in trackers.items():
            if k not in known:
                self._last_extra[k] = np.array(v, np.float32, copy=True)

        for key in _INTERNAL_POS_KEYS:
            if key not in trackers:
                continue
            meas = np.asarray(trackers[key], dtype=np.float64)
            if not np.all(np.isfinite(meas)):
                continue

            if key not in self._pos or (t - self._t_meas[key]) > _MAX_DT or t < self._t_meas[key]:
                self._pos[key] = meas.copy()
                self._vel[key] = np.zeros(3, np.float64)
                self._last_meas[key] = meas.copy()
                self._pending_glitch.pop(key, None)
                self._err[key] = _ErrorDecay()
                self._t_meas[key] = t
                self._last_sample_t[key] = t
                continue

            dt = t - self._t_meas[key]
            if dt <= 1e-5:
                continue

            # Glitch gate against last accepted measurement; if 2 consecutive frames agree on a jump, accept as real.
            implied_speed = float(np.linalg.norm(meas - self._last_meas[key])) / dt
            if implied_speed > _GLITCH_SPEED:
                prev_glitch = self._pending_glitch.get(key)
                if prev_glitch is not None and float(np.linalg.norm(meas - prev_glitch)) / dt <= _GLITCH_SPEED:
                    # Two consecutive frames agree: genuine fast teleport/re-entry -> snap cleanly.
                    self._pos[key] = meas.copy()
                    self._vel[key] = np.zeros(3, np.float64)
                    self._last_meas[key] = meas.copy()
                    self._pending_glitch.pop(key, None)
                    self._err[key].reset()
                    self._t_meas[key] = t
                    self._last_sample_t[key] = t
                else:
                    self._pending_glitch[key] = meas.copy()
                continue
            self._pending_glitch.pop(key, None)

            # Capture current output (pos, vel) right before updating state so we can re-anchor C1-continuously.
            last_st = self._last_sample_t.get(key, self._t_meas[key])
            dt_since_sample = max(0.0, t - last_st)
            old_tp, old_tv = self._target_at(key, t)
            old_dp, old_dv = self._err[key].evaluate(max(0.0, t - self._t_meas[key]), omega)
            prev_out_pos = old_tp + old_dp
            prev_out_vel = old_tv + old_dv

            # Speed-adaptive One-Euro-style cutoff on position & velocity
            inst_vel = np.clip((meas - self._last_meas[key]) / dt, -_MAX_VEL, _MAX_VEL)
            a_vel = _alpha(dt, max(2.0, self.min_cutoff_hz * 1.5))
            # On sudden reversal/stop (e.g. bottom of a squat), bleed off stale velocity immediately
            if float(np.dot(inst_vel, self._vel[key])) < 0.0:
                v_est = 0.5 * inst_vel
            else:
                v_est = self._vel[key] + a_vel * (inst_vel - self._vel[key])
            speed = float(np.linalg.norm(v_est))

            # Deadzone velocity when nearly stationary so sensor noise is never projected forward.
            if self.vel_deadzone > 0.0:
                if speed <= self.vel_deadzone:
                    v_est = v_est * (speed / self.vel_deadzone) * 0.25
                elif speed < 2.0 * self.vel_deadzone:
                    w = (speed - self.vel_deadzone) / self.vel_deadzone
                    v_est = v_est * (0.25 + 0.75 * w)

            cutoff = self.min_cutoff_hz + self.speed_slope * speed
            a_pos = _alpha(dt, cutoff)
            pred_pos = self._pos[key] + self._vel[key] * dt
            new_pos = pred_pos + a_pos * (meas - pred_pos)

            self._pos[key] = new_pos
            self._vel[key] = np.clip(v_est, -_MAX_VEL, _MAX_VEL)
            self._last_meas[key] = meas.copy()
            self._t_meas[key] = t

            # Re-anchor error decay if we have already been sampling continuously
            if dt_since_sample < _MAX_DT:
                new_tp, new_tv = self._target_at(key, t)
                self._err[key].reanchor(prev_out_pos, prev_out_vel, new_tp, new_tv, omega)
            else:
                self._err[key].reset()

        # Rotation vectors: store previous and new target for smooth NLERP between camera frames
        rot_keys = list(ROT_SINGLES) + [k for pair in ROT_PAIRS for k in pair]
        if self._rot_t_meas is not None and (t - self._rot_t_meas) <= _MAX_DT and t > self._rot_t_meas:
            dt_r = t - self._rot_t_meas
            self._rot_dt_est = 0.8 * self._rot_dt_est + 0.2 * dt_r
        for rk in rot_keys:
            if rk not in trackers:
                continue
            rv = np.asarray(trackers[rk], dtype=np.float32)
            if rk in self._rot_state and self._rot_t_meas is not None and (t - self._rot_t_meas) <= _MAX_DT:
                # Blend from current interpolated value toward the new measurement over next frame interval
                frac = min(1.0, max(0.0, (t - self._rot_t_meas) / max(1e-3, self._rot_dt_est)))
                cur = self._rot_prev[rk] + frac * (self._rot_state[rk] - self._rot_prev[rk])
                self._rot_prev[rk] = cur
            else:
                self._rot_prev[rk] = rv.copy()
            self._rot_state[rk] = rv.copy()
        self._rot_t_meas = t
        self._has_state = True

    def sample(self, t: float) -> dict[str, np.ndarray] | None:
        """Evaluate the upsampled tracker pose at timestamp t with zero blocking."""
        if not self._has_state:
            return None

        omega = 2.0 * math.pi * max(2.0, self.blend_hz)
        out: dict[str, np.ndarray] = {}

        for key in _INTERNAL_POS_KEYS:
            if key not in self._pos:
                continue
            dt_meas = max(0.0, t - self._t_meas[key])
            last_st = self._last_sample_t.get(key, self._t_meas[key])
            if (t - last_st) > _MAX_DT:
                self._err[key].reset()
            tp, _ = self._target_at(key, t)
            dp, _ = self._err[key].evaluate(dt_meas, omega)
            out[key] = (tp + dp).astype(np.float32)
            self._last_sample_t[key] = t

        # Smoothly interpolate rotation vectors over the expected frame interval, then orthonormalize pairs
        rot_frac = 1.0
        if self._rot_t_meas is not None:
            rot_frac = min(1.0, max(0.0, (t - self._rot_t_meas) / max(1e-3, self._rot_dt_est)))
        for rk in ROT_SINGLES:
            if rk in self._rot_state:
                v = self._rot_prev[rk] + rot_frac * (self._rot_state[rk] - self._rot_prev[rk])
                out[rk] = _normalize(v, self._rot_state[rk])
        for k1, k2 in ROT_PAIRS:
            if k1 in self._rot_state and k2 in self._rot_state:
                v1 = self._rot_prev[k1] + rot_frac * (self._rot_state[k1] - self._rot_prev[k1])
                v2 = self._rot_prev[k2] + rot_frac * (self._rot_state[k2] - self._rot_prev[k2])
                out[k1], out[k2] = _orthonormalize_pair(v1, v2)

        for k, v in self._last_extra.items():
            out[k] = v.copy()
        return out


class UpsampleCalibrator:
    """Two-phase (10 s) auto-calibrator for TrackerUpsampler.

    Phase 1 (0..3 s): User stands still -> measures per-axis 3D noise floor (sigma)
      and camera frame rate, tuning min_cutoff_hz and vel_deadzone.
    Phase 2 (3..10 s): User moves around, squats, waves -> measures dynamic speed/accel
      and frame-time p90, tuning horizon_ms, speed_slope, and blend_hz.
    """

    STILL_SECS = 3.0
    TOTAL_SECS = 10.0
    _CAL_KEYS = ("head", "hips", "left_foot", "right_foot", "left_knee", "right_knee")

    def __init__(self) -> None:
        self._t0: float | None = None
        self._frames: list[tuple[float, dict[str, np.ndarray]]] = []

    def update(self, trackers: dict[str, np.ndarray], t: float) -> tuple[str, str]:
        """Record a camera frame. Returns (state, message) where state is 'still', 'move', or 'done'."""
        if self._t0 is None:
            self._t0 = t
        snap = {k: np.array(trackers[k], dtype=np.float64, copy=True) for k in self._CAL_KEYS if k in trackers}
        if snap:
            self._frames.append((t, snap))

        elapsed = t - self._t0
        if elapsed < self.STILL_SECS:
            rem = math.ceil(self.STILL_SECS - elapsed)
            return "still", f"Hold still ({rem}s) — measuring camera noise..."
        if elapsed < self.TOTAL_SECS:
            rem = math.ceil(self.TOTAL_SECS - elapsed)
            return "move", f"Move around, squat & wave ({rem}s)..."
        return "done", "Calibration complete"

    def compute(self) -> dict[str, float]:
        """Compute tuned upsampler parameters from the recorded frames."""
        if len(self._frames) < 10:
            return {
                "horizon_ms": 45.0,
                "min_cutoff_hz": 2.0,
                "speed_slope": 2.5,
                "blend_hz": 10.0,
                "vel_deadzone": 0.06,
                "cam_fps": 0.0,
                "noise_mm": 0.0,
            }

        t0 = self._frames[0][0]
        times = np.array([f[0] for f in self._frames], dtype=np.float64)
        dts = np.diff(times)
        dts = dts[(dts > 1e-4) & (dts < 0.25)]
        dt_mean = float(np.mean(dts)) if len(dts) else 1.0 / 30.0
        dt_p90 = float(np.percentile(dts, 90)) if len(dts) else dt_mean
        cam_fps = 1.0 / max(1e-3, dt_mean)

        # Phase 1: stationary noise floor via second-difference MAD (invariant to slow drift)
        still_frames = [f[1] for f in self._frames if (f[0] - t0) <= self.STILL_SECS]
        if len(still_frames) < 5:
            still_frames = [f[1] for f in self._frames[:min(15, len(self._frames))]]

        sigmas: list[float] = []
        for k in self._CAL_KEYS:
            pts = np.array([fr[k] for fr in still_frames if k in fr], dtype=np.float64)
            if len(pts) >= 5:
                d2 = np.diff(pts, n=2, axis=0)
                # For i.i.d. Gaussian noise sigma, std(x[n+2] - 2x[n+1] + x[n]) = sqrt(6) * sigma.
                mad = np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0) * 1.4826
                sigmas.append(float(np.mean(mad) / math.sqrt(6.0)))
        noise_m = float(np.median(sigmas)) if sigmas else 0.004

        # Phase 2: dynamic speeds
        move_frames = [(f[0], f[1]) for f in self._frames if (f[0] - t0) > self.STILL_SECS]
        if len(move_frames) < 5:
            move_frames = self._frames

        speeds: list[float] = []
        for i in range(1, len(move_frames)):
            dt = move_frames[i][0] - move_frames[i - 1][0]
            if dt <= 1e-4 or dt > 0.25:
                continue
            for k in self._CAL_KEYS:
                if k in move_frames[i][1] and k in move_frames[i - 1][1]:
                    spd = float(np.linalg.norm(move_frames[i][1][k] - move_frames[i - 1][1][k])) / dt
                    if spd < _GLITCH_SPEED:
                        speeds.append(spd)
        p95_speed = float(np.percentile(speeds, 95)) if speeds else 1.2

        # Derive balanced parameters:
        # - horizon_ms: cover p90 camera frame interval + small margin, clamped 15..80 ms
        horizon_ms = round(float(np.clip(dt_p90 * 1000.0 * 1.15, 15.0, 80.0)), 1)
        # - vel_deadzone: ~2.5x velocity noise floor (sigma / dt_mean), clamped 0.02..0.18 m/s
        vel_noise = noise_m / max(1e-3, dt_mean)
        vel_deadzone = round(float(np.clip(vel_noise * 2.5, 0.02, 0.18)), 3)
        # - min_cutoff_hz: lower for noisier cameras, higher for clean cameras
        noise_mm = noise_m * 1000.0
        min_cutoff_hz = round(float(np.clip(3.2 - 0.22 * noise_mm, 1.0, 4.0)), 2)
        # - speed_slope: higher for dynamic movers, tempered by noise
        dynamism = float(np.clip(p95_speed / 1.5, 0.5, 2.0))
        speed_slope = round(float(np.clip(2.2 * dynamism - 0.12 * noise_mm, 1.0, 5.0)), 2)
        # - blend_hz: scales with camera rate so innovation error decays within ~1-1.5 frames
        blend_hz = round(float(np.clip(0.45 * cam_fps, 6.0, 18.0)), 1)

        return {
            "horizon_ms": horizon_ms,
            "min_cutoff_hz": min_cutoff_hz,
            "speed_slope": speed_slope,
            "blend_hz": blend_hz,
            "vel_deadzone": vel_deadzone,
            "cam_fps": round(cam_fps, 1),
            "noise_mm": round(noise_mm, 1),
        }
