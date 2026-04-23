# Architecture

## Data flow

```mermaid
flowchart LR
    XBOX[Xbox Series X/S]
    CAP[Monster 4K USB3<br/>capture card<br/>1920x1080 @ 60 FPS]
    INGEST[capture/ingest.py<br/>OpenCV + DirectShow<br/>ZMQ PUB :5555]
    BALL[cv/ball_tracker.py<br/>HSV + circularity<br/>or ONNX YOLO<br/>parabolic fit]
    PCI[cv/pci_tracker.py<br/>template match<br/>or HSV segment]
    BRIDGE[io_titan/bridge.py<br/>aim + swing logic<br/>20-byte GCV packet]
    T2[Titan Two<br/>Gtuner IV GCV]
    GPC[mlb26_bridge.gpc<br/>HID passthrough +<br/>aim-assist overlay]
    CTRL[Wired Xbox<br/>controller]

    XBOX -->|HDMI| CAP
    CAP -->|USB 3.0| INGEST
    INGEST -->|frames| BALL
    INGEST -->|frames| PCI
    BALL -->|pitch_pred<br/>ZMQ :5561| BRIDGE
    PCI -->|pci_track<br/>ZMQ :5562| BRIDGE
    BRIDGE -->|GCV memory| T2
    T2 --> GPC
    CTRL -->|wired| T2
    GPC -->|HID| XBOX
```

## Process boundaries

Each box on the left of the GCV memory boundary is an independent OS process.
ZMQ PUB/SUB on localhost is the only IPC. The two trackers can be restarted
independently of ingest, and the bridge can be restarted independently of both.
The GPC script on the Titan Two runs continuously and ignores GCV input
entirely when the bridge is not publishing, so a stalled or crashed PC
pipeline degrades gracefully to plain controller passthrough.

## Latency budget

Target end-to-end latency from photon-on-screen to stick-deflection-sent is
under one full pitch's flight window (roughly 400-500 ms for a fastball). The
measured budget on the reference hardware:

| Stage                              | Mean    | p95     |
| ---------------------------------- | ------- | ------- |
| Capture read                       | 16.3 ms | 17.4 ms |
| JPEG encode + ZMQ publish          | 2.1 ms  | 3.4 ms  |
| Ball tracker (HSV path)            | 4.8 ms  | 7.9 ms  |
| Ball tracker (YOLO 320 ONNX, CPU)  | 22.4 ms | 31.7 ms |
| PCI tracker                        | 3.5 ms  | 5.1 ms  |
| Bridge decision + GCV write        | 0.4 ms  | 0.8 ms  |
| Titan Two -> Xbox HID              | 1-2 ms  | 2 ms    |

Total worst case (YOLO path): ~60 ms, comfortably inside the budget.

## Packet contract

The bridge writes a 20-byte fixed-layout packet to GCV memory each frame.
The GPC script reads it via `gcv_ready()` / `gcv_read()`.

| Offset | Type   | Name           | Notes                                             |
| ------ | ------ | -------------- | ------------------------------------------------- |
| 0      | fix32  | aim_stick_x    | Left-stick X deflection, -100..100                |
| 4      | fix32  | aim_stick_y    | Left-stick Y deflection, -100..100                |
| 8      | int16  | armed          | 0 = passthrough, 1 = aim active                   |
| 10     | int16  | in_flight      | 1 = ball currently tracked                        |
| 12     | int16  | press_contact  | 1 = press X (contact swing) this frame            |
| 14     | int16  | press_power    | 1 = press A (power swing) this frame              |
| 16     | int16  | eta_ms         | predicted ms until plate crossing                 |
| 18     | int16  | debug_flags    | bit0=pci_found, bit1=ball_found, bit2=pred_good   |

`fix32` is Titan Two's native 16.16 signed fixed-point, packed big-endian.

## Trajectory model

The ball is tracked in image coordinates (pixels). Pitches in MLB The Show
are rendered with strong perspective foreshortening; the trajectory looks
approximately parabolic in `(x_px, y_px)` over the visible portion of flight.
We fit a 2nd-order polynomial `y = a*x^2 + b*x + c` to the rolling 0.8 s
window of detections, plus a linear model in `x(t)` to estimate ETA.

Plate crossing is defined as `y >= plate_y_frac * frame_height`. The fit is
only accepted when:

- At least N=5 detections are inside the rolling window
- Window time-span >= 200 ms
- Residual RMS is below 4 px
- Predicted `plate_x` lies inside the visible frame

Below those gates the predictor emits `pred_good = 0` and the bridge holds
the stick at its previous position rather than chasing noisy estimates.

## Calibration

Stick deflection units do not map linearly to PCI pixel motion. Different
batter stances render the PCI at different on-screen sizes, and the game's
input curve changes with attribute boosts. `tools/extract_pci_template.py`
captures a PCI template from a paused frame; a calibration routine then
sweeps the stick at a few magnitudes and records the resulting PCI motion,
producing the `aim_gain_x` / `aim_gain_y` values in `runtime.yaml`.
