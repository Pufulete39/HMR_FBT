"""Floor clipping prevention: SteamVR HMD anchoring + SlimeVR-style floor clamp, plus Legacy VRC Upright mode."""
from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

# How much of the head's drop each tracker follows; feet stay on the floor
_FOLLOW = {"head": 1.0, "chest": 1.0, "hips": 1.0, "left_elbow": 1.0, "right_elbow": 1.0,
           "left_knee": 0.5, "right_knee": 0.5}


class _TrackedDevicePose(ctypes.Structure):
    _fields_ = [
        ("mDeviceToAbsoluteTracking", ctypes.c_float * 12),
        ("vVelocity", ctypes.c_float * 3),
        ("vAngularVelocity", ctypes.c_float * 3),
        ("eTrackingResult", ctypes.c_int32),
        ("bPoseIsValid", ctypes.c_bool),
        ("bDeviceIsConnected", ctypes.c_bool),
    ]


def _find_openvr_dll() -> Path | None:
    """Locate SteamVR's openvr_api.dll from openvrpaths.vrpath or standard Steam paths."""
    if not sys.platform.startswith("win"):
        return None
    candidates: list[Path] = []
    local = os.environ.get("LOCALAPPDATA")
    if local:
        vrpath = Path(local) / "openvr" / "openvrpaths.vrpath"
        if vrpath.is_file():
            try:
                data = json.loads(vrpath.read_text(encoding="utf-8"))
                for rt in data.get("runtime", []):
                    candidates.append(Path(rt) / "bin" / "win64" / "openvr_api.dll")
            except (OSError, ValueError, TypeError):
                pass
    pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    candidates.append(Path(pf86) / "Steam" / "steamapps" / "common" / "SteamVR" / "bin" / "win64" / "openvr_api.dll")
    for p in candidates:
        if p.is_file():
            return p
    return None


class SteamVRHmdReader:
    """Reads the real SteamVR HMD 3D position (TrackingUniverseStanding, y=0 is floor) with zero camera latency."""

    _GET_POSE_SLOT = 11  # IVRSystem::GetDeviceToAbsoluteTrackingPose in FnTable:IVRSystem_019..022

    def __init__(self) -> None:
        self._dll = None
        self._get_pose = None
        self._poses = (_TrackedDevicePose * 64)()
        self._next_retry_t = 0.0
        self._connected = False
        self._lock = threading.Lock()

    def _try_connect(self) -> bool:
        now = time.perf_counter()
        if now < self._next_retry_t:
            return False
        self._next_retry_t = now + 2.0
        dll_path = _find_openvr_dll()
        if dll_path is None:
            return False
        try:
            dll = ctypes.CDLL(str(dll_path))
            dll.VR_InitInternal.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
            dll.VR_InitInternal.restype = ctypes.c_uint32
            dll.VR_ShutdownInternal.argtypes = []
            dll.VR_ShutdownInternal.restype = None
            dll.VR_GetGenericInterface.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
            dll.VR_GetGenericInterface.restype = ctypes.c_void_p

            err = ctypes.c_int32(0)
            # 3 = VRApplication_Background (never auto-launches SteamVR)
            token = dll.VR_InitInternal(ctypes.byref(err), 3)
            if token == 0 or err.value != 0:
                return False

            fn_ptr = None
            for ver in (b"FnTable:IVRSystem_022", b"FnTable:IVRSystem_021",
                        b"FnTable:IVRSystem_020", b"FnTable:IVRSystem_019"):
                err.value = 0
                ptr = dll.VR_GetGenericInterface(ver, ctypes.byref(err))
                if ptr and err.value == 0:
                    fn_ptr = ptr
                    break
            if not fn_ptr:
                dll.VR_ShutdownInternal()
                return False

            vtable = (ctypes.c_void_p * 20).from_address(fn_ptr)
            fn_addr = vtable[self._GET_POSE_SLOT]
            if not fn_addr:
                dll.VR_ShutdownInternal()
                return False

            proto = ctypes.CFUNCTYPE(
                None, ctypes.c_int32, ctypes.c_float,
                ctypes.POINTER(_TrackedDevicePose), ctypes.c_uint32,
            )
            self._dll = dll
            self._get_pose = proto(fn_addr)
            self._connected = True
            return True
        except Exception:
            self._dll = None
            self._get_pose = None
            self._connected = False
            return False

    def read_hmd_pos(self) -> tuple[float, float, float] | None:
        """Return (x, y, z) in SteamVR standing space (metres, y=0 at floor), or None if unavailable."""
        with self._lock:
            if not self._connected and not self._try_connect():
                return None
            try:
                # 1 = TrackingUniverseStanding
                self._get_pose(1, 0.0, self._poses, 64)
                hmd = self._poses[0]
                if not hmd.bDeviceIsConnected or not hmd.bPoseIsValid:
                    return None
                m = hmd.mDeviceToAbsoluteTracking
                x, y, z = float(m[3]), float(m[7]), float(m[11])
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    return None
                return (x, y, z)
            except Exception:
                self.close()
                return None

    def close(self) -> None:
        with self._lock:
            if self._connected and self._dll is not None:
                try:
                    self._dll.VR_ShutdownInternal()
                except Exception:
                    pass
            self._dll = None
            self._get_pose = None
            self._connected = False


class UprightListener:
    """Listens on VRChat's OSC output port for the built-in Upright parameter."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9001,
                 notify_event: threading.Event | None = None):
        self.value: float | None = None
        self.time = 0.0
        self.seq = 0
        self.error: str | None = None
        self._notify = notify_event
        self._lock = threading.Lock()
        self._last_pkt_t: float | None = None
        self._ema_dt: float | None = None
        self._server = None
        try:
            from pythonosc.dispatcher import Dispatcher
            from pythonosc.osc_server import BlockingOSCUDPServer
            d = Dispatcher()
            d.map("/avatar/parameters/Upright", self._on_upright)
            self._server = BlockingOSCUDPServer((host, port), d)
        except OSError as e:    # another OSC app already owns the port
            self.error = f"Can't listen on port {port} for VRChat's head height: {e}"
            return
        threading.Thread(target=self._server.serve_forever, name="upright-osc", daemon=True).start()

    def _on_upright(self, _addr, value, *_rest) -> None:
        now = time.perf_counter()
        wall = time.time()
        val = float(value)
        with self._lock:
            if self._last_pkt_t is not None:
                dt = now - self._last_pkt_t
                if (1.0 / 240.0) <= dt <= 0.25:
                    self._ema_dt = dt if self._ema_dt is None else (0.85 * self._ema_dt + 0.15 * dt)
            self._last_pkt_t = now
            self.value = val
            self.time = wall
            self.seq += 1
        if self._notify is not None:
            self._notify.set()

    def latest(self, max_age_s: float = 30.0) -> float | None:
        """The newest Upright value, or None if VRChat hasn't sent one recently.

        VRChat only sends /avatar/parameters/Upright when the value changes, so
        keep the last known value across multi-second pauses while standing still.
        """
        with self._lock:
            val, t = self.value, self.time
        return val if val is not None and time.time() - t < max_age_s else None

    def rate_hz(self, max_age_s: float = 0.5) -> float | None:
        """Estimated incoming VRChat OSC rate in Hz (15..240), or None if not actively receiving."""
        with self._lock:
            ema_dt, t, val = self._ema_dt, self.time, self.value
        if val is None or ema_dt is None or (time.time() - t) >= max_age_s:
            return None
        return float(max(15.0, min(240.0, 1.0 / ema_dt)))

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class HeadLead:
    """Legacy VRChat head-height mode: shifts upper body using VRChat's Upright OSC parameter."""

    def __init__(self, learn_tau_s: float = 1.2, warmup_s: float = 1.5, max_shift_m: float = 0.45):
        self.learn_tau_s = learn_tau_s
        self.warmup_s = warmup_s
        self.max_shift_m = max_shift_m
        self.reset()

    def reset(self) -> None:
        self.stand_h: float | None = None    # camera eyes-above-feet height while standing, metres
        self.stand_u: float | None = None    # Upright while standing
        self._stand_elapsed = 0.0
        self._last_obs_t: float | None = None
        self.shift = 0.0

    @staticmethod
    def _cam_height(trackers: dict[str, np.ndarray]) -> float:
        # Neck-level midpoint (head/ears + chest) avoids HMD-occluded eyes
        head_y = float(trackers["head"][1])
        anchor_y = 0.5 * (head_y + float(trackers["chest"][1])) if "chest" in trackers else head_y
        return float(anchor_y - min(trackers["left_foot"][1], trackers["right_foot"][1]))

    def observe(self, meas_trackers: dict[str, np.ndarray], upright: float | None, t: float) -> None:
        """Learn standing height from raw measured camera frames (never from predicted/upsampled poses)."""
        if upright is None:
            self._last_obs_t = t
            return
        cam_h = self._cam_height(meas_trackers)
        dt = (t - self._last_obs_t) if (self._last_obs_t is not None and 0.0 < (t - self._last_obs_t) < 0.5) else 0.0
        self._last_obs_t = t
        if upright > 0.9:
            if self.stand_h is None or self.stand_u is None:
                self.stand_h = cam_h
                self.stand_u = upright
            elif dt > 0.0:
                k = 1.0 - math.exp(-dt / max(0.1, self.learn_tau_s))
                self.stand_h += (cam_h - self.stand_h) * k
                self.stand_u += (upright - self.stand_u) * k
            self._stand_elapsed += dt if dt > 0.0 else (1.0 / 30.0)

    def apply(self, trackers: dict[str, np.ndarray], upright: float | None) -> dict[str, np.ndarray]:
        """Shift upper body to match VRChat's head height. Safe to call at high OSC/sender rate."""
        if upright is None or self._stand_elapsed < self.warmup_s or self.stand_h is None or not self.stand_u:
            self.shift = 0.0
            return trackers
        cam_h = self._cam_height(trackers)
        vrc_drop = (self.stand_u - upright) / self.stand_u * self.stand_h
        cam_drop = self.stand_h - cam_h
        missing = vrc_drop - cam_drop
        fade = float(np.clip((self.max_shift_m - abs(missing)) / (0.5 * self.max_shift_m), 0.0, 1.0))
        self.shift = missing * fade
        out = dict(trackers)
        for key, follow in _FOLLOW.items():
            if key in out:
                p = np.array(out[key], np.float32)
                p[1] -= self.shift * follow
                out[key] = p
        return out

    def __call__(self, trackers: dict[str, np.ndarray], upright: float | None, t: float) -> dict[str, np.ndarray]:
        self.observe(trackers, upright, t)
        return self.apply(trackers, upright)


class FloorClipFixer:
    """SlimeVR-inspired floor clipping fix: anchors upper body to SteamVR HMD height + clamps feet above floor.

    1) Anchors head/chest/hips directly to real SteamVR HMD height (0 ms latency, 90-120 Hz) when available,
       eliminating 15 fps camera vertical jumps, or falls back to VRChat Upright.
    2) Leaves knees unshifted during crouches (avoiding 2-bone IK knee overshoot).
    3) Clamps feet at or above the learned standing floor plane (y >= floor_y) so feet never sink underground.
    """

    def __init__(self, learn_tau_s: float = 1.2, warmup_s: float = 1.5,
                 cam_smooth_tau_s: float = 0.25, max_shift_m: float = 0.70):
        self.learn_tau_s = learn_tau_s
        self.warmup_s = warmup_s
        self.cam_smooth_tau_s = cam_smooth_tau_s
        self.max_shift_m = max_shift_m
        self.reset()

    def reset(self) -> None:
        self.floor_y: float | None = None
        self.stand_h: float | None = None
        self.stand_hmd_y: float | None = None
        self.stand_u: float | None = None
        self._cam_h_smooth: float | None = None
        self._stand_elapsed = 0.0
        self._last_obs_t: float | None = None
        self.shift = 0.0

    @staticmethod
    def _anchor_y(trackers: dict[str, np.ndarray]) -> float:
        # Neck-level midpoint (head + chest) is unoccluded by the HMD visor and always upsampled
        head_y = float(trackers["head"][1])
        return 0.5 * (head_y + float(trackers["chest"][1])) if "chest" in trackers else head_y

    @classmethod
    def _cam_height_and_floor(cls, trackers: dict[str, np.ndarray]) -> tuple[float, float]:
        floor_y = float(min(trackers["left_foot"][1], trackers["right_foot"][1]))
        return float(cls._anchor_y(trackers) - floor_y), floor_y

    def observe(self, meas_trackers: dict[str, np.ndarray],
                hmd_y: float | None, upright: float | None, t: float) -> None:
        """Learn standing floor_y and standing HMD height from raw measured frames."""
        cam_h, cam_floor = self._cam_height_and_floor(meas_trackers)
        dt = (t - self._last_obs_t) if (self._last_obs_t is not None and 0.0 < (t - self._last_obs_t) < 0.5) else 0.0
        self._last_obs_t = t

        if self._cam_h_smooth is None:
            self._cam_h_smooth = cam_h
        elif dt > 0.0:
            a_cam = 1.0 - math.exp(-dt / max(0.05, self.cam_smooth_tau_s))
            self._cam_h_smooth += (cam_h - self._cam_h_smooth) * a_cam

        # Only learn during the initial warmup while standing; once warmed up, freeze the floor
        # and standing baselines so looking up/down or leaning never moves the floor.
        if self._stand_elapsed >= self.warmup_s:
            return

        is_standing = (upright > 0.9) if (upright is not None) else True
        if is_standing:
            if self.floor_y is None or self.stand_h is None:
                self.floor_y = cam_floor
                self.stand_h = cam_h
            elif dt > 0.0:
                k = 1.0 - math.exp(-dt / max(0.1, self.learn_tau_s))
                # Bias floor_y slightly toward the higher standing foot estimate so noise doesn't sink the floor
                self.floor_y = max(self.floor_y + (cam_floor - self.floor_y) * k, cam_floor - 0.01)
                self.stand_h += (cam_h - self.stand_h) * k
            if hmd_y is not None:
                if self.stand_hmd_y is None:
                    self.stand_hmd_y = hmd_y
                elif dt > 0.0:
                    k = 1.0 - math.exp(-dt / max(0.1, self.learn_tau_s))
                    self.stand_hmd_y += (hmd_y - self.stand_hmd_y) * k
            if upright is not None:
                if self.stand_u is None:
                    self.stand_u = upright
                elif dt > 0.0:
                    k = 1.0 - math.exp(-dt / max(0.1, self.learn_tau_s))
                    self.stand_u += (upright - self.stand_u) * k
            self._stand_elapsed += dt if dt > 0.0 else (1.0 / 30.0)

    def apply(self, trackers: dict[str, np.ndarray],
              hmd_y: float | None, upright: float | None) -> dict[str, np.ndarray]:
        """Apply direct HMD/Upright upper-body anchoring + SlimeVR-style foot floor-clamping."""
        if self._stand_elapsed < self.warmup_s or self.floor_y is None or self.stand_h is None:
            self.shift = 0.0
            return trackers

        out = dict(trackers)
        anchor_y = self._anchor_y(out)

        # Compute exact downward shift needed for upper body without subtracting noisy 15 fps cam_h:
        # target_anchor_y is placed at the real HMD height above floor_y.
        shift = 0.0
        if hmd_y is not None and self.stand_hmd_y is not None:
            target_anchor_y = self.floor_y + self.stand_h - (self.stand_hmd_y - hmd_y)
            shift = anchor_y - target_anchor_y
        elif upright is not None and self.stand_u:
            target_anchor_y = self.floor_y + (upright / self.stand_u) * self.stand_h
            shift = anchor_y - target_anchor_y

        # Deadband small head-tilt shifts (looking up/down moves HMD ~2-4 cm without crouching)
        dead = 0.04
        if abs(shift) <= dead:
            shift = 0.0
        else:
            shift = math.copysign(abs(shift) - dead, shift)

        fade = float(np.clip((self.max_shift_m - abs(shift)) / (0.5 * self.max_shift_m), 0.0, 1.0))
        self.shift = shift * fade

        # Shift upper body (hips slightly less than head so torso lean doesn't push hips too low)
        for key, mult in (("head", 1.0), ("chest", 1.0), ("left_elbow", 1.0), ("right_elbow", 1.0), ("hips", 0.9)):
            if key in out:
                p = np.array(out[key], np.float32)
                p[1] -= self.shift * mult
                if key == "hips":
                    p[1] = max(p[1], float(self.floor_y + 0.24))
                out[key] = p

        # Clamp knees above floor_y + 0.12 m and below hips without adding a springy crouch shift
        hips_y = float(out["hips"][1]) if "hips" in out else float(self.floor_y + 0.40)
        for kkey in ("left_knee", "right_knee"):
            if kkey in out:
                kp = np.array(out[kkey], np.float32)
                kp[1] = float(np.clip(kp[1], self.floor_y + 0.12, max(self.floor_y + 0.12, hips_y - 0.05)))
                out[kkey] = kp

        # SlimeVR-style Floor Clip: clamp feet at >= floor_y (proportional margin for deep squats where toes pitch down)
        foot_margin = min(0.05, max(0.0, self.shift - 0.05) * 0.12)
        foot_floor = float(self.floor_y + foot_margin)
        for fkey in ("left_foot", "right_foot"):
            if fkey in out and float(out[fkey][1]) < foot_floor:
                fp = np.array(out[fkey], np.float32)
                fp[1] = foot_floor
                out[fkey] = fp

        return out
