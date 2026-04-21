"""Ball tracker.

Subscribes to capture frames, finds the ball via HSV + circularity, keeps a
rolling window of detections, and emits:
  - ball_track events each frame with the most-confident detection (or miss)
  - pitch_pred events once a fittable trajectory accumulates (plate_x + eta_ms)

Classical CV only. Tune HSV and radius bounds via configs/runtime.yaml.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cv._common import (  # noqa: E402
    event_subscriber,
    iter_latest_frames,
    load_config,
    make_frame_subscriber,
    make_pub,
    send_event,
)

console = Console()

TRAJ_WINDOW_S = 0.8
MIN_FIT_POINTS = 4
FIT_USE_LAST_N = 8
PITCH_GAP_MS = 300
MIN_DOWN_PX = 30
STATIC_WINDOW = 3
STATIC_SPREAD_PX = 3.0
BAN_ZONE_MS = 1500
BAN_ZONE_PX = 6
PITCH_START_MAX_Y = 500

MAX_STEP_PX = 200

class Detection:
    __slots__ = ("ts_ns", "x", "y", "r", "score")
    def __init__(self, ts_ns: int, x: float, y: float, r: float, score: float):
        self.ts_ns = ts_ns
        self.x = x
        self.y = y
        self.r = r
        self.score = score

def detect_ball(frame: np.ndarray, cfg: dict) -> Detection | None:
    pd = cfg["cv"]["pitch_detect"]
    hsv_low = np.array(pd["ball_hsv_low"], dtype=np.uint8)
    hsv_high = np.array(pd["ball_hsv_high"], dtype=np.uint8)
    r_min = float(pd["min_ball_radius_px"])
    r_max = float(pd["max_ball_radius_px"])

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_low, hsv_high)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Detection | None = None
    best_score = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < np.pi * r_min * r_min * 0.5:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r < r_min or r > r_max:
            continue

        circ_area = np.pi * r * r
        score = float(area / circ_area) if circ_area > 0 else 0.0
        if score < 0.6:
            continue
        if score > best_score:
            best_score = score
            best = Detection(ts_ns=0, x=float(cx), y=float(cy), r=float(r), score=score)
    return best

def try_fit(trail: deque[Detection], plate_y_px: float) -> tuple[float, float] | None:
    """Return (plate_x_px, eta_ms_from_now) or None if not fittable."""
    if len(trail) < MIN_FIT_POINTS:
        return None

    recent = list(trail)[-FIT_USE_LAST_N:]
    ys = np.array([d.y for d in recent], dtype=np.float64)
    if ys.max() - ys.min() < MIN_DOWN_PX:
        return None

    if (ys[-1] - ys[0]) < -30:
        return None

    t0 = recent[0].ts_ns
    ts = np.array([(d.ts_ns - t0) / 1e9 for d in recent], dtype=np.float64)
    xs = np.array([d.x for d in recent], dtype=np.float64)

    ay, by, cy = np.polyfit(ts, ys, 2)
    bx, cx = np.polyfit(ts, xs, 1)

    disc = by * by - 4 * ay * (cy - plate_y_px)
    if disc < 0 or abs(ay) < 1e-6:
        return None
    sqrt_d = float(np.sqrt(disc))
    t_candidates = [(-by + sqrt_d) / (2 * ay), (-by - sqrt_d) / (2 * ay)]
    t_cross = None
    for tc in t_candidates:
        if tc > ts[-1]:
            if t_cross is None or tc < t_cross:
                t_cross = tc
    if t_cross is None:
        return None
    now_ns = time.time_ns()
    plate_ns = t0 + int(t_cross * 1e9)
    eta_ms = (plate_ns - now_ns) / 1e6
    if eta_ms < 0 or eta_ms > 2000:
        return None
    plate_x = bx * t_cross + cx
    return float(plate_x), float(eta_ms)

def main() -> int:
    ap = argparse.ArgumentParser(description="Ball tracker + parabolic pitch-prediction.")
    ap.add_argument("--duration", type=float, default=0.0, help="Stop after N seconds (0 = run forever).")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-frame status lines.")
    args = ap.parse_args()

    cfg = load_config()
    capture_ep = cfg["capture"]["publish_endpoint"]
    ball_ep = cfg["cv"]["ball_events_endpoint"]
    plate_y_frac = float(cfg["cv"].get("plate_y_frac", 0.72))

    sub = make_frame_subscriber(capture_ep)
    pub = make_pub(ball_ep)
    console.print(f"[green]ball_tracker[/green] sub={capture_ep} pub={ball_ep}")

    trail: deque[Detection] = deque(maxlen=64)
    banned: deque = deque(maxlen=32)
    pitch_id = 0
    last_det_ns: int | None = None
    t_end = time.perf_counter() + args.duration if args.duration > 0 else None
    frames = 0
    hits = 0
    preds = 0
    t_report = time.perf_counter()

    try:
        for meta, frame in iter_latest_frames(sub, timeout_ms=3000):
            if t_end is not None and time.perf_counter() >= t_end:
                break
            frames += 1
            ts_ns = int(meta["ts_ns"])
            h = int(meta.get("h", frame.shape[0]))
            plate_y_px = h * plate_y_frac

            while banned and banned[0][2] <= ts_ns:
                banned.popleft()

            det = detect_ball(frame, cfg)
            if det is not None:

                in_banned = any(
                    abs(det.x - bx) < BAN_ZONE_PX and abs(det.y - by) < BAN_ZONE_PX
                    for (bx, by, _) in banned
                )
                if in_banned:
                    send_event(pub, {
                        "type": "ball_miss",
                        "seq": int(meta["seq"]),
                        "ts_ns": ts_ns,
                        "reason": "banned_zone",
                    })
                    continue

                det.ts_ns = ts_ns

                if last_det_ns is not None and (ts_ns - last_det_ns) > PITCH_GAP_MS * 1e6:
                    trail.clear()
                    pitch_id += 1

                if trail:
                    last_d = trail[-1]
                    dx = det.x - last_d.x
                    dy_step = det.y - last_d.y
                    if (dx * dx + dy_step * dy_step) ** 0.5 > MAX_STEP_PX:
                        trail.clear()
                        pitch_id += 1

                if len(trail) == 0 and det.y > PITCH_START_MAX_Y:
                    send_event(pub, {
                        "type": "ball_miss",
                        "seq": int(meta["seq"]),
                        "ts_ns": ts_ns,
                        "reason": "not_pitch_start",
                        "det_y": det.y,
                    })
                    continue

                trail.append(det)
                last_det_ns = ts_ns

                cutoff = ts_ns - int(TRAJ_WINDOW_S * 1e9)
                while trail and trail[0].ts_ns < cutoff:
                    trail.popleft()

                if len(trail) >= STATIC_WINDOW:
                    recent = list(trail)[-STATIC_WINDOW:]
                    rxs = [d.x for d in recent]
                    rys = [d.y for d in recent]
                    spread = max(max(rxs) - min(rxs), max(rys) - min(rys))
                    if spread < STATIC_SPREAD_PX:
                        cx = sum(rxs) / len(rxs)
                        cy = sum(rys) / len(rys)
                        banned.append((cx, cy, ts_ns + int(BAN_ZONE_MS * 1e6)))
                        trail.clear()
                        last_det_ns = None
                        send_event(pub, {
                            "type": "ball_miss",
                            "seq": int(meta["seq"]),
                            "ts_ns": ts_ns,
                            "reason": "static_ui_banned",
                            "banned_x": cx, "banned_y": cy,
                        })
                        continue

                hits += 1
                send_event(pub, {
                    "type": "ball_track",
                    "seq": int(meta["seq"]),
                    "ts_ns": ts_ns,
                    "pitch_id": pitch_id,
                    "x": det.x, "y": det.y, "r": det.r,
                    "score": det.score,
                })

                fit = try_fit(trail, plate_y_px)
                if fit is not None:
                    plate_x, eta_ms = fit
                    preds += 1
                    send_event(pub, {
                        "type": "pitch_pred",
                        "seq": int(meta["seq"]),
                        "ts_ns": ts_ns,
                        "pitch_id": pitch_id,
                        "plate_x": plate_x,
                        "plate_y": plate_y_px,
                        "eta_ms": eta_ms,
                        "n_points": len(trail),
                    })
            else:
                send_event(pub, {
                    "type": "ball_miss",
                    "seq": int(meta["seq"]),
                    "ts_ns": ts_ns,
                })

            now = time.perf_counter()
            if not args.quiet and now - t_report >= 5.0:
                console.print(f"[dim]  ball: {frames} frames, {hits} hits, {preds} preds, trail={len(trail)}[/dim]")
                t_report = now
    except TimeoutError as e:
        console.print(f"[red]ball_tracker: {e}. Is capture/ingest.py running?[/red]")
        return 2
    except KeyboardInterrupt:
        console.print("[yellow]ball_tracker interrupted.[/yellow]")
    finally:
        sub.close(0)
        pub.close(0)
    console.print(f"[bold]ball_tracker summary:[/bold] frames={frames} hits={hits} preds={preds}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
