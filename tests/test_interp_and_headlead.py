"""Unit tests for zero-latency tracker upsampling, auto-calibration, and VRC head-height tracking."""
import threading
import time
import unittest

import numpy as np

from hmr_fbt.footlock import BoneLockCalibrator, LegBoneLock
from hmr_fbt.interp import POS_KEYS, TrackerUpsampler, UpsampleCalibrator
from hmr_fbt.upright import FloorClipCalibrator, FloorClipFixer, HeadLead, UprightListener


def _make_pose(x: float = 0.0, y: float = 1.0, z: float = 2.0, yaw_rad: float = 0.0) -> dict[str, np.ndarray]:
    pose = {k: np.array([x, y, z], np.float32) for k in POS_KEYS}
    pose["head"] = np.array([x, y + 0.7, z], np.float32)
    pose["eyes"] = np.array([x, y + 0.65, z], np.float32)
    pose["left_foot"] = np.array([x - 0.1, y - 0.9, z], np.float32)
    pose["right_foot"] = np.array([x + 0.1, y - 0.9, z], np.float32)
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    pose["hips_right"] = np.array([c, 0.0, s], np.float32)
    pose["hips_up"] = np.array([0.0, 1.0, 0.0], np.float32)
    pose["left_foot_dir"] = np.array([-s, 0.0, c], np.float32)
    pose["left_foot_right"] = np.array([c, 0.0, s], np.float32)
    pose["right_foot_dir"] = np.array([-s, 0.0, c], np.float32)
    pose["right_foot_right"] = np.array([c, 0.0, s], np.float32)
    pose["chest_right"] = np.array([c, 0.0, s], np.float32)
    return pose


class TestTrackerUpsampler(unittest.TestCase):
    def test_step_is_smoothed_without_large_jumps(self):
        up = TrackerUpsampler(horizon_ms=30.0, min_cutoff_hz=2.5, speed_slope=2.5, blend_hz=10.0)
        t = 0.0
        for _ in range(10):
            up.update(_make_pose(x=0.0), t)
            up.sample(t)
            t += 1.0 / 30.0

        # Step 10 cm on X
        up.update(_make_pose(x=0.10), t)
        samples = []
        for i in range(12):
            s = up.sample(t + i * (1.0 / 120.0))
            samples.append(float(s["hips"][0]))
        max_step = max(abs(samples[i] - samples[i - 1]) for i in range(1, len(samples)))
        self.assertLess(max_step, 0.025, f"Expected smooth 120 Hz steps (<< 10 cm raw step), got {max_step}")
        self.assertGreater(samples[-1], 0.04)

    def test_constant_velocity_tracks_without_steady_state_lag(self):
        up = TrackerUpsampler(horizon_ms=50.0, min_cutoff_hz=4.0, speed_slope=4.0, blend_hz=14.0, vel_deadzone=0.02)
        vx = 0.6  # m/s
        dt_cam = 1.0 / 30.0
        t = 0.0
        for _ in range(45):
            up.update(_make_pose(x=vx * t), t)
            # sample mid-frame
            up.sample(t + 0.5 * dt_cam)
            t += dt_cam

        # Sample right at next frame midpoint and compare against true vx * t_sample
        t_sample = t + 0.5 * dt_cam
        out = up.sample(t_sample)
        err = abs(float(out["hips"][0]) - vx * t_sample)
        self.assertLess(err, 0.015, f"Steady-state constant-velocity lag too high: {err:.4f} m")

    def test_coast_stops_after_last_measurement(self):
        up = TrackerUpsampler(horizon_ms=40.0)
        t = 0.0
        for _ in range(20):
            up.update(_make_pose(x=0.8 * t), t)
            t += 1.0 / 30.0
        p1 = float(up.sample(t + 0.20)["hips"][0])
        p2 = float(up.sample(t + 0.40)["hips"][0])
        self.assertAlmostEqual(p1, p2, places=3)

    def test_glitch_rejection_and_fast_kick_acceptance(self):
        up = TrackerUpsampler()
        t = 0.0
        for _ in range(5):
            up.update(_make_pose(x=0.0), t)
            t += 1.0 / 15.0

        # Genuine fast kick at 15 fps: 0.5 m in 66.7 ms = 7.5 m/s (< 20 m/s) -> accepted
        up.update(_make_pose(x=0.5), t)
        s_kick = up.sample(t)
        self.assertGreater(float(s_kick["hips"][0]), 0.05)

        # Single-frame teleport glitch: 3.0 m in 66.7 ms = 45 m/s (> 20 m/s) -> rejected
        t += 1.0 / 15.0
        up.update(_make_pose(x=3.5), t)
        s_glitch = up.sample(t)
        self.assertLess(float(s_glitch["hips"][0]), 1.0)

        # Second consecutive frame at x=3.5 -> genuine teleport/re-entry -> snaps cleanly
        t += 1.0 / 15.0
        up.update(_make_pose(x=3.5), t)
        s_recover = up.sample(t)
        self.assertAlmostEqual(float(s_recover["hips"][0]), 3.5, places=3)

    def test_rotation_basis_stays_orthonormal(self):
        up = TrackerUpsampler()
        up.update(_make_pose(yaw_rad=0.0), 0.0)
        up.update(_make_pose(yaw_rad=0.8), 1.0 / 15.0)
        out = up.sample(1.0 / 15.0 + 0.02)
        hr, hu = out["hips_right"], out["hips_up"]
        self.assertAlmostEqual(float(np.linalg.norm(hr)), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(hu)), 1.0, places=5)
        self.assertAlmostEqual(float(np.dot(hr, hu)), 0.0, places=5)


class TestUpsampleCalibrator(unittest.TestCase):
    def test_compute_bounds(self):
        cal = UpsampleCalibrator()
        rng = np.random.default_rng(7)
        t = 0.0
        dt = 1.0 / 20.0
        for i in range(210):
            x = 0.0 if t < 3.0 else 0.4 * np.sin(2.0 * (t - 3.0))
            pose = _make_pose(x=float(x))
            for k in POS_KEYS:
                pose[k] = pose[k] + rng.normal(0.0, 0.003, size=3).astype(np.float32)
            state, _ = cal.update(pose, t)
            if state == "done":
                break
            t += dt
        cfg = cal.compute()
        self.assertGreaterEqual(cfg["horizon_ms"], 15.0)
        self.assertLessEqual(cfg["horizon_ms"], 80.0)
        self.assertAlmostEqual(cfg["cam_fps"], 20.0, delta=1.0)
        self.assertGreater(cfg["noise_mm"], 0.5)


class TestHeadLeadAndUprightRate(unittest.TestCase):
    def test_head_lead_runs_at_high_rate_on_low_rate_camera(self):
        hl = HeadLead(learn_tau_s=1.0, warmup_s=1.0)
        stand_pose = _make_pose(y=1.0)  # eyes=1.65, feet=0.10 -> cam_h=1.55
        # Warm up at 15 fps for 1.5 s
        t = 0.0
        for _ in range(25):
            hl.observe(stand_pose, 1.0, t)
            t += 1.0 / 15.0

        # VRChat reports crouch (Upright drops to 0.8 -> ~0.31m drop, within max_shift_m=0.45m) BEFORE camera sees it
        out = hl.apply(stand_pose, 0.8)
        self.assertLess(float(out["head"][1]), float(stand_pose["head"][1]) - 0.1)
        # Feet stay on the floor
        self.assertAlmostEqual(float(out["left_foot"][1]), float(stand_pose["left_foot"][1]), places=5)

    def test_upright_listener_tracks_rate_and_wakes_event(self):
        ev = threading.Event()
        # Bind on ephemeral port 0 so test never collides with VRChat
        listener = UprightListener(port=0, notify_event=ev)
        try:
            for i in range(10):
                listener._on_upright("/avatar/parameters/Upright", 1.0)
                time.sleep(0.01)  # ~100 Hz
            self.assertTrue(ev.is_set())
            rate = listener.rate_hz()
            self.assertIsNotNone(rate)
            self.assertGreaterEqual(rate, 40.0)
            self.assertLessEqual(rate, 150.0)
        finally:
            listener.close()

    def test_floor_clip_fixer_hmd_anchor_and_floor_clamp(self):
        fc = FloorClipFixer(learn_tau_s=1.0, warmup_s=1.0)
        stand_pose = _make_pose(y=1.0)  # feet at y=0.10, eyes at y=1.65
        t = 0.0
        for _ in range(25):
            fc.observe(stand_pose, hmd_y=1.60, upright=1.0, t=t)
            t += 1.0 / 15.0

        # 0) Small head tilt (~3 cm) stays small and doesn't sink feet
        out0 = fc.apply(stand_pose, hmd_y=1.57, upright=1.0)
        self.assertGreaterEqual(float(out0["left_foot"][1]), 0.10 - 1e-5)

        # 1) HMD drops 0.30 m (crouch) before camera sees it -> upper body drops 0.30 m, feet stay at floor (0.10)
        out = fc.apply(stand_pose, hmd_y=1.30, upright=None)
        self.assertAlmostEqual(float(out["head"][1]), float(stand_pose["head"][1]) - 0.30, delta=0.02)
        self.assertGreaterEqual(float(out["left_foot"][1]), 0.10 - 1e-5)

        # 2) Foot dips below floor (y = -0.05 < floor_y = 0.10) -> SlimeVR-style floor clamp lifts foot to floor_y
        clip_pose = _make_pose(y=1.0)
        clip_pose["left_foot"] = np.array([-0.1, -0.05, 2.0], np.float32)
        clip_pose["right_foot"] = np.array([0.1, -0.02, 2.0], np.float32)
        out2 = fc.apply(clip_pose, hmd_y=1.60, upright=1.0)
        self.assertGreaterEqual(float(out2["left_foot"][1]), 0.10 - 1e-4)
        self.assertGreaterEqual(float(out2["right_foot"][1]), 0.10 - 1e-4)

        # 3) Fast deep downward crouch (0.50 m) before 15 fps camera sees knees bend:
        #    knees follow halfway (0.5x) and feet stay at floor_y
        stand_pose["left_knee"] = np.array([-0.1, 0.52, 2.0], np.float32)
        stand_pose["right_knee"] = np.array([0.1, 0.52, 2.0], np.float32)
        out3 = fc.apply(stand_pose, hmd_y=1.10, upright=None)
        self.assertLess(float(out3["left_knee"][1]), 0.52)
        self.assertGreaterEqual(float(out3["left_foot"][1]), 0.10 - 1e-4)

    def test_floor_clip_calibrator_bounds_and_toggle(self):
        cal = FloorClipCalibrator()
        t = 0.0
        dt = 1.0 / 15.0
        for _ in range(160):
            drop = 0.0 if t < 2.0 else 0.35 * max(0.0, np.sin(2.0 * (t - 2.0)))
            pose = _make_pose(y=1.0)
            pose["head"][1] -= drop
            pose["chest"][1] -= drop * 0.95
            pose["hips"][1] -= drop * 0.85
            pose["left_knee"][1] = max(0.25, float(pose["left_knee"][1] - drop * 0.3))
            pose["right_knee"][1] = max(0.25, float(pose["right_knee"][1] - drop * 0.3))
            state, _ = cal.update(pose, hmd_y=1.60 - float(drop), t=t)
            if state == "done":
                break
            t += dt
        cfg = cal.compute()
        self.assertGreaterEqual(cfg["hip_follow"], 0.70)
        self.assertLessEqual(cfg["hip_follow"], 1.05)
        self.assertGreaterEqual(cfg["cam_smooth_tau_s"], 0.15)
        self.assertLessEqual(cfg["cam_smooth_tau_s"], 0.38)

        fc = FloorClipFixer()
        self.assertFalse(fc.cal_active)
        fc.set_calibration(active=True, **cfg)
        self.assertTrue(fc.cal_active)

    def test_leg_bone_lock_preserves_segment_lengths(self):
        bl = LegBoneLock(warmup_frames=5)
        pose = _make_pose(y=1.0)
        pose["left_knee"] = np.array([-0.1, 0.55, 2.0], np.float32)
        pose["right_knee"] = np.array([0.1, 0.55, 2.0], np.float32)
        for _ in range(5):
            bl(pose)

        # Stretch leg artificially (e.g. HMR noise/crouch stretch) -> locked back to learned lengths
        stretched = dict(pose)
        stretched["left_knee"] = np.array([-0.1, 0.30, 2.0], np.float32)
        stretched["left_foot"] = np.array([-0.1, -0.30, 2.0], np.float32)
        out = bl(stretched)
        d_hk = float(np.linalg.norm(out["left_knee"] - out["hips"]))
        d_kf = float(np.linalg.norm(out["left_foot"] - out["left_knee"]))
        expected_hk = float(np.linalg.norm(pose["left_knee"] - pose["hips"]))
        expected_kf = float(np.linalg.norm(pose["left_foot"] - pose["left_knee"]))
        self.assertAlmostEqual(d_hk, expected_hk, places=4)
        self.assertAlmostEqual(d_kf, expected_kf, places=4)

        cal = BoneLockCalibrator()
        for i in range(5):
            st, _ = cal.update(pose, t=float(i))
        self.assertEqual(st, "done")
        res = cal.compute()
        self.assertAlmostEqual(res["left_hk"], expected_hk, places=3)
        self.assertAlmostEqual(res["left_kf"], expected_kf, places=3)


if __name__ == "__main__":
    unittest.main()
