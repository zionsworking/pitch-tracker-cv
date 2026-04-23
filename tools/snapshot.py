"""One-shot detection snapshot.

Opens the capture card directly (bypasses ZMQ), grabs one frame, runs the
ball and PCI detectors, and saves an annotated PNG to logs/snapshot.png.
Useful for eyeballing what the current HSV ranges actually pick up on
whatever screen the Xbox is showing right now.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capture.ingest import open_capture  # noqa: E402
from cv._common import load_config  # noqa: E402
from cv.ball_tracker import detect_ball  # noqa: E402
from cv.pci_tracker import detect_by_hsv as pci_detect  # noqa: E402

console = Console()
OUT_DIR = Path(__file__).resolve().parents[1] / "logs"

def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cap = open_capture(cfg)
    if cap is None or not cap.isOpened():
        console.print("[red]Could not open capture card.[/red]")
        return 2

    for _ in range(5):
        cap.read()
        time.sleep(0.02)

    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        console.print("[red]Capture returned no frame.[/red]")
        return 2

    raw_out = OUT_DIR / "snapshot_raw.png"
    cv2.imwrite(str(raw_out), frame)
    console.print(f"[green]Saved raw  -> {raw_out}[/green]")

    overlay = frame.copy()
    h, w = frame.shape[:2]
    plate_y = int(h * float(cfg["cv"].get("plate_y_frac", 0.72)))
    cv2.line(overlay, (0, plate_y), (w, plate_y), (255, 255, 255), 1, cv2.LINE_AA)

    ball = detect_ball(frame, cfg)
    if ball is not None:
        cv2.circle(overlay, (int(ball.x), int(ball.y)), max(int(ball.r), 4), (0, 255, 255), 2)
        cv2.putText(
            overlay,
            f"ball r={ball.r:.0f} s={ball.score:.2f}",
            (int(ball.x) + 10, int(ball.y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA,
        )
        console.print(f"[bold]ball:[/bold] x={ball.x:.0f} y={ball.y:.0f} r={ball.r:.1f} score={ball.score:.2f}")
    else:
        console.print("[yellow]ball: none[/yellow]")

    pci = pci_detect(frame, cfg["cv"]["pci"])
    if pci is not None:
        cv2.circle(overlay, (int(pci["x"]), int(pci["y"])), int(pci["r"]), (0, 255, 0), 2)
        cv2.putText(
            overlay,
            f"pci r={pci['r']:.0f}",
            (int(pci["x"]) + 10, int(pci["y"]) + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA,
        )
        console.print(f"[bold]pci:[/bold]  x={pci['x']:.0f} y={pci['y']:.0f} r={pci['r']:.1f} score={pci['score']:.2f}")
    else:
        console.print("[yellow]pci:  none[/yellow]")

    out = OUT_DIR / "snapshot.png"
    cv2.imwrite(str(out), overlay)
    console.print(f"[green]Saved -> {out}[/green]")
    return 0

if __name__ == "__main__":
    sys.exit(main())
