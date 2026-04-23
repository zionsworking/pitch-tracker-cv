"""GCVWorker for MLB The Show 26 aim assist.

Runs inside Gtuner IV's Computer Vision (GCV) module. Gtuner IV captures video
from the Monster capture card at 60fps and calls GCVWorker.process(frame) each
frame. This class:

  1. Detects the baseball and PCI (Plate Coverage Indicator) using classical CV.
  2. Predicts plate-crossing x from a rolling trajectory fit.
  3. Packs an aim-assist command payload into gcvdata (≤255 bytes) for the
     paired GPC script (mlb26_bridge.gpc) to read via gcv_ready()/gcv_read().

gcvdata layout:
  offset  type    name          notes
  0       fix32   aim_stick_x   left-stick X deflection (-100..100)
  4       fix32   aim_stick_y   left-stick Y deflection (-100..100)
  8       int16   armed         0 = passthrough, 1 = aim active
  10      int16   in_flight     1 = ball currently tracked
  12      int16   press_contact 1 = press X (contact swing) THIS FRAME
  14      int16   press_power   1 = press A (power swing) THIS FRAME
  16      int16   eta_ms        predicted ms until ball crosses plate
  18      int16   debug_flags   bit0=pci_found, bit1=ball_found, bit2=pred_good

All fix32 values are 32-bit fixed-point (Titan Two native). We pack them as
big-endian 4-byte signed integers scaled by 65536 (16.16).
"""
from __future__ import annotations

import struct
import time
from collections import deque

import cv2
import numpy as np

try:
    from gtuner import *  # noqa: F401,F403
    GTUNER_AVAILABLE = True
except ImportError:
    GTUNER_AVAILABLE = False

BALL_HSV_LOW = np.array([0, 0, 175], dtype=np.uint8)
BALL_HSV_HIGH = np.array([180, 70, 255], dtype=np.uint8)
BALL_CREAM_HSV_LOW = np.array([8, 6, 135], dtype=np.uint8)
BALL_CREAM_HSV_HIGH = np.array([45, 105, 255], dtype=np.uint8)
BALL_WHITE_HSV_LOW = np.array([0, 0, 185], dtype=np.uint8)
BALL_WHITE_HSV_HIGH = np.array([180, 48, 255], dtype=np.uint8)
BALL_MIN_R = 2.5
BALL_MAX_R = 18.0
BALL_MIN_CIRC = 0.50

BALL_SEARCH_X_FRAC = (0.396, 0.602)
BALL_SEARCH_Y_FRAC = (0.260, 0.746)
BALL_TRACK_X_FRAC = (0.30, 0.62)
BALL_TRACK_Y_FRAC = (0.22, 0.90)
BALL_ACQUIRE_X_FRAC = (0.42, 0.55)
BALL_ACQUIRE_Y_FRAC = (0.27, 0.43)
BALL_ACQUIRE_MAX_R = 8.5
BALL_TRACK_MAX_STEP_PX = 115.0
BALL_TRACK_LOST_MS = 140

PITCH_LANE_TOP_Y_FRAC = 0.24
PITCH_LANE_BOTTOM_Y_FRAC = 0.93
PITCH_LANE_TOP_HALF_W_FRAC = 0.10
PITCH_LANE_BOTTOM_HALF_W_FRAC = 0.24
PITCH_RELEASE_X_FRAC = 0.36
PITCH_PLATE_X_FRAC = 0.32

BALL_MOG_HISTORY = 90
BALL_MOG_VAR_THRESHOLD = 24
BALL_MOG_LEARNING_RATE = 0.02
BALL_MIN_MOTION_DELTA_PX = 4.0
BALL_MOTION_MAX_GAP_MS = 220
BALL_MAX_UPWARD_STEP_PX = 2.0

PCI_HSV_LOW = np.array([45, 140, 140], dtype=np.uint8)
PCI_HSV_HIGH = np.array([75, 255, 255], dtype=np.uint8)
PCI_SEARCH_X = (0.35, 0.65)
PCI_SEARCH_Y = (0.35, 0.75)
PCI_MIN_GREEN_PX = 150

SZ_CX_FRAC = 0.499
SZ_CY_FRAC = 0.503
SZ_W_FRAC  = 0.206
SZ_H_FRAC  = 0.486

SWING_LEAD_PX = 80
SWING_ZONE_X_PAD_PX = 0
SWING_ZONE_Y_PAD_PX = 0
SWING_BALL_MIN_R = 0.0

SWING_FIRE_MIN_Y_FRAC = 0.25

PLATE_Y_FRAC = SZ_CY_FRAC + SZ_H_FRAC / 2.0
TRAJ_WINDOW_S = 0.8
MIN_FIT_POINTS = 4
FIT_USE_LAST_N = 8
PITCH_GAP_MS = 300
MAX_STEP_PX = 200
PITCH_START_MAX_Y = 500
STATIC_WINDOW = 3
STATIC_SPREAD_PX = 3.0
BAN_ZONE_MS = 600
BAN_ZONE_PX = 4

AIM_GAIN_X = 0.35
AIM_GAIN_Y = 0.30
AIM_DEADZONE_PX = 2
AIM_MAX_STICK = 90.0
BALL_MEMORY_MS = 500
BALL_SWING_MEMORY_MS = 240

CONTACT_TRIGGER_ETA_MS = 160
CONTACT_MAX_AIM_ERR_PX = 18
SWING_HOLD_MS = 450

DEBUG_FORCE_AIM = False

def _fix32(value: float) -> bytes:
    """Encode float as Titan Two fix32 (16.16 signed, BIG-endian)."""
    v = int(round(value * 65536.0))
    v = max(-2**31, min(2**31 - 1, v))
    return struct.pack(">i", v)

def _int16(value: int) -> bytes:
    v = max(-32768, min(32767, int(value)))
    return struct.pack(">h", v)

class _Ball:
    __slots__ = ("ts_ns", "x", "y", "r")
    def __init__(self, ts_ns, x, y, r):
        self.ts_ns, self.x, self.y, self.r = ts_ns, x, y, r

class GCVWorker:
    """Gtuner IV computer-vision worker. Called per frame.

    Gtuner IV invokes: GCVWorker(width, height). The (width, height) are the
    captured frame dimensions (e.g. 1920, 1080).
    """

    def __init__(self, width, height):
        import os
        os.chdir(os.path.dirname(__file__))
        self.width = width
        self.height = height
        self.trail: deque = deque(maxlen=64)
        self.banned: deque = deque(maxlen=32)
        self.last_det_ns: int | None = None
        self.last_pci = None
        self.pitch_id = 0

        self.gcvdata = bytearray(20)
        for i in range(20):
            self.gcvdata[i] = 0

        self.last_ball_pos = None
        self.last_ball_ts = 0
        self.last_ball_r = 0.0
        self.last_ball_vel = (0.0, 0.0)
        self.ball_track_active = False
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=BALL_MOG_HISTORY,
            varThreshold=BALL_MOG_VAR_THRESHOLD,
            detectShadows=False,
        )
        self.prev_ball_candidate = None

        self.last_swing_ts = 0

        self.swing_hold_until = 0

    def __del__(self):
        try:
            del self.gcvdata
        except Exception:
            pass

    def _pitch_lane_mask(self, h, w):
        top_y = h * PITCH_LANE_TOP_Y_FRAC
        bottom_y = h * PITCH_LANE_BOTTOM_Y_FRAC
        top_x = w * PITCH_RELEASE_X_FRAC
        bottom_x = w * PITCH_PLATE_X_FRAC
        top_half_w = w * PITCH_LANE_TOP_HALF_W_FRAC
        bottom_half_w = w * PITCH_LANE_BOTTOM_HALF_W_FRAC
        pts = np.array([
            [top_x - top_half_w, top_y],
            [top_x + top_half_w, top_y],
            [bottom_x + bottom_half_w, bottom_y],
            [bottom_x - bottom_half_w, bottom_y],
        ], dtype=np.int32)
        lane = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(lane, pts, 255)
        return lane

    def _detect_ball(self, frame, ts_ns):
        h, w = frame.shape[:2]
        x0, x1 = int(w * BALL_TRACK_X_FRAC[0]), int(w * BALL_TRACK_X_FRAC[1])
        y0, y1 = int(h * BALL_TRACK_Y_FRAC[0]), int(h * BALL_TRACK_Y_FRAC[1])
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return None

        roi = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        cream = cv2.inRange(hsv, BALL_CREAM_HSV_LOW, BALL_CREAM_HSV_HIGH)
        white = cv2.inRange(hsv, BALL_WHITE_HSV_LOW, BALL_WHITE_HSV_HIGH)
        mask = cv2.bitwise_or(cream, white)
        fgmask = self.bg_sub.apply(roi, learningRate=BALL_MOG_LEARNING_RATE)
        _, fgmask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), 1)
        fgmask = cv2.dilate(fgmask, np.ones((3, 3), np.uint8), 1)
        mask = cv2.bitwise_and(mask, fgmask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), 1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_score = None, 0.0
        prev_for_score = self.prev_ball_candidate if self.ball_track_active else None
        if prev_for_score is not None:
            _, _, prev_ts = prev_for_score
            if (ts_ns - prev_ts) > BALL_TRACK_LOST_MS * 1_000_000:
                self.ball_track_active = False
                self.prev_ball_candidate = None
                self.last_ball_vel = (0.0, 0.0)
                prev_for_score = None
        acquire_x0 = w * BALL_ACQUIRE_X_FRAC[0]
        acquire_x1 = w * BALL_ACQUIRE_X_FRAC[1]
        acquire_y0 = h * BALL_ACQUIRE_Y_FRAC[0]
        acquire_y1 = h * BALL_ACQUIRE_Y_FRAC[1]
        for c in contours:
            area = cv2.contourArea(c)
            if area < np.pi * BALL_MIN_R * BALL_MIN_R * 0.5:
                continue
            (cx, cy), r = cv2.minEnclosingCircle(c)
            if r < BALL_MIN_R or r > BALL_MAX_R:
                continue
            circ = float(area / (np.pi * r * r)) if r > 0 else 0.0
            if circ < BALL_MIN_CIRC:
                continue
            cmask = np.zeros_like(mask)
            cv2.circle(cmask, (int(cx), int(cy)), max(1, int(r)), 255, -1)
            mean_h, mean_s, mean_v, _ = cv2.mean(hsv, mask=cmask)
            if mean_v < 135 or mean_s > 115:
                continue
            cx_g = float(cx) + x0
            cy_g = float(cy) + y0
            score = circ
            if prev_for_score is None:
                if not (acquire_x0 <= cx_g <= acquire_x1 and acquire_y0 <= cy_g <= acquire_y1):
                    continue
                if r > BALL_ACQUIRE_MAX_R:
                    continue
            else:
                prev_x, prev_y, prev_ts = prev_for_score
                if cy_g + BALL_MAX_UPWARD_STEP_PX < prev_y:
                    continue
                dt = max(0.0, (ts_ns - prev_ts) / 1e9)
                vx, vy = self.last_ball_vel
                pred_x = prev_x + vx * dt if vy > 0 else prev_x
                pred_y = prev_y + vy * dt if vy > 0 else prev_y
                d = ((cx_g - pred_x) ** 2 + (cy_g - pred_y) ** 2) ** 0.5
                if d > BALL_TRACK_MAX_STEP_PX:
                    continue
                score += 3.0 * max(0.0, 1.0 - d / BALL_TRACK_MAX_STEP_PX)
            if score > best_score:
                best_score = score
                best = _Ball(ts_ns, cx_g, cy_g, float(r))
        if best is None:
            if self.prev_ball_candidate is not None:
                _, _, prev_ts = self.prev_ball_candidate
                if (ts_ns - prev_ts) > BALL_TRACK_LOST_MS * 1_000_000:
                    self.prev_ball_candidate = None
                    self.ball_track_active = False
                    self.last_ball_vel = (0.0, 0.0)
            return None

        prev = self.prev_ball_candidate
        self.prev_ball_candidate = (best.x, best.y, ts_ns)
        if prev is None:
            self.ball_track_active = True
            self.last_ball_vel = (0.0, 0.0)
            return best
        prev_x, prev_y, prev_ts = prev
        if (ts_ns - prev_ts) > BALL_TRACK_LOST_MS * 1_000_000:
            self.ball_track_active = True
            return best

        motion_delta = ((best.x - prev_x) ** 2 + (best.y - prev_y) ** 2) ** 0.5
        if motion_delta < BALL_MIN_MOTION_DELTA_PX:
            return None
        if best.y + BALL_MAX_UPWARD_STEP_PX < prev_y:
            return None
        self.ball_track_active = True
        return best

    def _detect_pci(self, frame):
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, PCI_HSV_LOW, PCI_HSV_HIGH)
        x0, x1 = int(w * PCI_SEARCH_X[0]), int(w * PCI_SEARCH_X[1])
        y0, y1 = int(h * PCI_SEARCH_Y[0]), int(h * PCI_SEARCH_Y[1])
        window = np.zeros_like(mask)
        window[y0:y1, x0:x1] = 255
        mask = cv2.bitwise_and(mask, window)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), 1)
        ys, xs = np.where(mask > 0)
        if len(xs) < PCI_MIN_GREEN_PX:
            return None
        return float(xs.mean()), float(ys.mean())

    def _try_fit(self, plate_y_px: float):
        trail = list(self.trail)[-FIT_USE_LAST_N:]
        if len(trail) < MIN_FIT_POINTS:
            return None
        ys = np.array([d.y for d in trail], dtype=np.float64)
        if ys.max() - ys.min() < 30:
            return None
        if (ys[-1] - ys[0]) < -30:
            return None
        t0 = trail[0].ts_ns
        ts = np.array([(d.ts_ns - t0) / 1e9 for d in trail], dtype=np.float64)
        xs = np.array([d.x for d in trail], dtype=np.float64)
        try:
            ay, by, cy = np.polyfit(ts, ys, 2)
            bx, cx = np.polyfit(ts, xs, 1)
        except Exception:
            return None
        disc = by * by - 4 * ay * (cy - plate_y_px)
        if disc < 0 or abs(ay) < 1e-6:
            return None
        sqrt_d = float(np.sqrt(disc))
        candidates = [(-by + sqrt_d) / (2 * ay), (-by - sqrt_d) / (2 * ay)]
        future = [t for t in candidates if t > ts[-1]]
        if not future:
            return None
        t_cross = min(future)
        plate_x = float(bx * t_cross + cx)
        eta_ms = float((t_cross - ts[-1]) * 1000.0)
        if eta_ms < 0 or eta_ms > 2000:
            return None
        return plate_x, eta_ms

    def process(self, frame):

        full_h, full_w = frame.shape[:2]
        small = cv2.resize(frame, (full_w // 2, full_h // 2), interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        ts_ns = time.time_ns()
        plate_y_px = h * PLATE_Y_FRAC
        scale = 2.0

        sz_cx = w * SZ_CX_FRAC
        sz_cy = h * SZ_CY_FRAC
        sz_w = w * SZ_W_FRAC
        sz_h = h * SZ_H_FRAC
        sz_left = sz_cx - sz_w / 2
        sz_right = sz_cx + sz_w / 2
        sz_top = sz_cy - sz_h / 2
        sz_bottom = sz_cy + sz_h / 2

        self.last_pci = (sz_cx, sz_cy)

        ball = self._detect_ball(small, ts_ns)
        ball_raw = ball
        if ball_raw is not None:
            if self.last_ball_pos is not None and self.last_ball_ts:
                dt = (ts_ns - self.last_ball_ts) / 1e9
                if 0.0 < dt <= BALL_MOTION_MAX_GAP_MS / 1000.0:
                    vx = (ball_raw.x - self.last_ball_pos[0]) / dt
                    vy = (ball_raw.y - self.last_ball_pos[1]) / dt
                    self.last_ball_vel = (vx, vy)
            self.last_ball_pos = (ball_raw.x, ball_raw.y)
            self.last_ball_r = ball_raw.r
            self.last_ball_ts = ts_ns

        if ball is not None:
            if self.last_det_ns is not None and (ts_ns - self.last_det_ns) > PITCH_GAP_MS * 1e6:
                self.trail.clear()
                self.pitch_id += 1
            if self.trail:
                last = self.trail[-1]
                d = ((ball.x - last.x) ** 2 + (ball.y - last.y) ** 2) ** 0.5
                if d > MAX_STEP_PX:
                    self.trail.clear()
                    self.pitch_id += 1
            if not self.trail and ball.y > PITCH_START_MAX_Y:
                ball = None
            if ball is not None:
                self.trail.append(ball)
                self.last_det_ns = ts_ns
                cutoff = ts_ns - int(TRAJ_WINDOW_S * 1e9)
                while self.trail and self.trail[0].ts_ns < cutoff:
                    self.trail.popleft()

        pred = self._try_fit(plate_y_px) if ball is not None else None

        aim_x = 0.0
        aim_y = 0.0
        press_contact = 0
        press_power = 0
        eta_ms = 0
        pred_good = 0
        target_x = None
        target_y = None
        ball_ready_to_swing = False
        pred_ready_to_swing = False

        pci_ref = self.last_pci if self.last_pci is not None else (w / 2.0, h * 0.55)

        if pred is not None:
            plate_x, eta_ms_f = pred
            eta_ms = int(max(0, min(32767, eta_ms_f)))
            pred_good = 1
            target_x = plate_x
            target_y = plate_y_px
        elif self.last_ball_pos is not None:
            if (ts_ns - self.last_ball_ts) <= BALL_MEMORY_MS * 1_000_000:
                age_s = (ts_ns - self.last_ball_ts) / 1e9
                vx, vy = self.last_ball_vel
                if vy > 0 and age_s <= BALL_SWING_MEMORY_MS / 1000.0:
                    target_x = self.last_ball_pos[0] + vx * age_s
                    target_y = self.last_ball_pos[1] + vy * age_s
                else:
                    target_x = self.last_ball_pos[0]
                    target_y = self.last_ball_pos[1]

        if target_x is not None:
            dx = target_x - pci_ref[0]
            dy = target_y - pci_ref[1]
            if abs(dx) > AIM_DEADZONE_PX:
                aim_x = max(-AIM_MAX_STICK, min(AIM_MAX_STICK, AIM_GAIN_X * dx))
            if abs(dy) > AIM_DEADZONE_PX:
                aim_y = max(-AIM_MAX_STICK, min(AIM_MAX_STICK, AIM_GAIN_Y * dy))

            residual = (dx ** 2 + dy ** 2) ** 0.5

        ball_x = self.last_ball_pos[0] if self.last_ball_pos is not None else 0
        ball_y = self.last_ball_pos[1] if self.last_ball_pos is not None else 0
        ball_age_s = (ts_ns - self.last_ball_ts) / 1e9 if self.last_ball_ts else 999.0
        vx, vy = self.last_ball_vel
        if self.last_ball_pos is not None and vy > 0 and ball_age_s <= BALL_SWING_MEMORY_MS / 1000.0:
            ball_x = self.last_ball_pos[0] + vx * ball_age_s
            ball_y = self.last_ball_pos[1] + vy * ball_age_s
        ball_recent = (self.last_ball_pos is not None and
                       (ts_ns - self.last_ball_ts) <= BALL_SWING_MEMORY_MS * 1_000_000)
        cooled_down = (ts_ns - self.last_swing_ts) > 1_500_000_000
        zone_pad_x = SWING_ZONE_X_PAD_PX / scale
        zone_pad_y = SWING_ZONE_Y_PAD_PX / scale
        swing_lead = SWING_LEAD_PX / scale
        in_zone_x = (sz_left - zone_pad_x) < ball_x < (sz_right + zone_pad_x)
        in_zone_y = (sz_top - zone_pad_y) < ball_y < (sz_bottom + zone_pad_y)

        hittable_size = self.last_ball_r >= SWING_BALL_MIN_R
        ball_ready_to_swing = self.ball_track_active and ball_recent and in_zone_x and in_zone_y and hittable_size
        pred_ready_to_swing = False
        if (ball_ready_to_swing or pred_ready_to_swing) and cooled_down:
            self.last_swing_ts = ts_ns
            self.swing_hold_until = ts_ns + SWING_HOLD_MS * 1_000_000

        if ts_ns < self.swing_hold_until:
            press_contact = 1

        armed = 1
        in_flight = 1 if (self.trail and ball is not None) else 0
        debug_flags = (1 if self.last_pci else 0) | (2 if ball else 0) | (4 if pred_good else 0)

        if DEBUG_FORCE_AIM:
            aim_x = 25.0
            aim_y = 0.0

        self.gcvdata[0:4]   = _fix32(aim_x)
        self.gcvdata[4:8]   = _fix32(aim_y)
        self.gcvdata[8:10]  = _int16(armed)
        self.gcvdata[10:12] = _int16(in_flight)
        self.gcvdata[12:14] = _int16(press_contact)
        self.gcvdata[14:16] = _int16(press_power)
        self.gcvdata[16:18] = _int16(eta_ms)
        self.gcvdata[18:20] = _int16(debug_flags)

        box_color = (0, 255, 255) if press_contact else ((0, 255, 0) if ball_ready_to_swing or pred_ready_to_swing else (190, 190, 190))
        cv2.rectangle(frame,
                      (int(sz_left * scale), int(sz_top * scale)),
                      (int(sz_right * scale), int(sz_bottom * scale)),
                      box_color, 4)
        if ball is not None:
            cv2.circle(frame, (int(ball.x * scale), int(ball.y * scale)), max(12, int(ball.r * scale)), (0, 255, 255), 2)
        if pred is not None:
            px, _ = pred
            cv2.drawMarker(frame, (int(px * scale), int(plate_y_px * scale)), (0, 128, 255), cv2.MARKER_CROSS, 48, 3)
            cv2.putText(frame, f"eta {eta_ms}ms aim=({aim_x:+.1f},{aim_y:+.1f}) contact={press_contact}",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        hud = f"v41 {'SWING' if press_contact else 'READY' if (ball_ready_to_swing or pred_ready_to_swing) else 'LOCK' if self.ball_track_active else 'WAIT'}"
        cv2.rectangle(frame, (16, full_h - 92), (430, full_h - 18), (0, 0, 0), -1)
        cv2.putText(frame, hud, (30, full_h - 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, box_color, 4, cv2.LINE_AA)

        return (frame, self.gcvdata)

try:
    import importlib.util as _importlib_util
    from pathlib import Path as _Path

    _MODEL_PATH = _Path(__file__).resolve().parents[1] / "configs" / "models" / "mlb26_ball.onnx"
    _YOLO_PATH = _Path(__file__).with_name("mlb26_gcv_yolo.py")
    if _MODEL_PATH.exists() and _YOLO_PATH.exists():
        _spec = _importlib_util.spec_from_file_location("_mlb26_gcv_yolo", str(_YOLO_PATH))
        if _spec is not None and _spec.loader is not None:
            _module = _importlib_util.module_from_spec(_spec)
            _spec.loader.exec_module(_module)
            GCVWorker = _module.GCVWorker
except Exception:
    pass
