"""Subscribe to ball and PCI event streams, append JSONL to logs/events_*.jsonl.

Runs for --duration seconds (default 60) then exits. Used to capture live
session data for offline analysis (plate_y calibration, detector stability).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import zmq
from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cv._common import event_subscriber, load_config  # noqa: E402

console = Console()
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--out", type=str, default=None, help="Output JSONL path.")
    args = ap.parse_args()

    cfg = load_config()
    ball_ep = cfg["cv"]["ball_events_endpoint"]
    pci_ep = cfg["cv"]["pci_events_endpoint"]

    if args.out:
        out_path = Path(args.out)
    else:
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = LOG_DIR / f"events_{ts}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ctx = zmq.Context.instance()
    ball_sub = event_subscriber(ball_ep, ctx=ctx)
    pci_sub = event_subscriber(pci_ep, ctx=ctx)
    poller = zmq.Poller()
    poller.register(ball_sub, zmq.POLLIN)
    poller.register(pci_sub, zmq.POLLIN)

    console.print(
        f"[green]Recording[/green] ball={ball_ep} pci={pci_ep} for {args.duration:.0f}s -> {out_path.name}"
    )

    n_ball = 0
    n_pci = 0
    n_pred = 0
    t_start = time.perf_counter()
    deadline = t_start + args.duration
    last_report = t_start
    with open(out_path, "w", encoding="utf-8") as f:
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            events = dict(poller.poll(timeout=int(min(remaining, 1.0) * 1000)))
            if ball_sub in events:
                while True:
                    try:
                        raw = ball_sub.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    try:
                        ev = json.loads(raw.decode("utf-8"))
                    except Exception:
                        continue
                    ev["_src"] = "ball"
                    f.write(json.dumps(ev) + "\n")
                    if ev.get("type") == "ball_track":
                        n_ball += 1
                    elif ev.get("type") == "pitch_pred":
                        n_pred += 1
            if pci_sub in events:
                while True:
                    try:
                        raw = pci_sub.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    try:
                        ev = json.loads(raw.decode("utf-8"))
                    except Exception:
                        continue
                    ev["_src"] = "pci"
                    f.write(json.dumps(ev) + "\n")
                    if ev.get("type") == "pci_track":
                        n_pci += 1
            now = time.perf_counter()
            if now - last_report >= 5.0:
                elapsed = now - t_start
                console.print(
                    f"[dim]  t={elapsed:5.1f}s  ball_hits={n_ball}  pci_hits={n_pci}  preds={n_pred}[/dim]"
                )
                last_report = now

    ball_sub.close(0); pci_sub.close(0); ctx.term()
    console.print(
        f"[bold green]Recorded[/bold green] ball_hits={n_ball} pci_hits={n_pci} preds={n_pred} "
        f"-> {out_path}"
    )
    return 0

if __name__ == "__main__":
    sys.exit(main())
