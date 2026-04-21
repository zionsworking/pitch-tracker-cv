"""PC-side bridge to Titan Two via HID vendor interface.

Sends 65-byte output reports (1-byte report ID + 64 payload bytes) that the
paired bridge.gpc script parses. Fail-safe: if you stop sending for >200 ms,
the GPC script zeroes all outputs.

Usage (Python API):
    with TitanBridge() as t:
        t.send(stick_lx=0, stick_ly=0, buttons={"A": True})  # press A
        time.sleep(0.15)
        t.send()  # release all
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

import pywinusb.hid as hid

VID = 0x2508
PID = 0x0032

PKT_MAGIC = 0xAA
CMD_SET = 0x01
CMD_DISARM = 0xFF

BUTTONS_LO = {
    "A": 0x01, "B": 0x02, "X": 0x04, "Y": 0x08,
    "LB": 0x10, "RB": 0x20, "BACK": 0x40, "START": 0x80,
}
BUTTONS_HI = {
    "LS": 0x01, "RS": 0x02,
    "UP": 0x04, "DOWN": 0x08, "LEFT": 0x10, "RIGHT": 0x20,
}

def _clamp_stick(v: float) -> int:
    v = int(round(v))
    if v > 100: return 100
    if v < -100: return -100
    return v & 0xFF

def _clamp_trigger(v: float) -> int:
    v = int(round(v))
    if v > 100: return 100
    if v < 0: return 0
    return v

@dataclass
class ControllerState:
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: frozenset = frozenset()

class TitanBridge:
    def __init__(self, vid: int = VID, pid: int = PID):
        self.vid = vid
        self.pid = pid
        self._dev = None
        self._out_report = None

    def open(self) -> None:
        filt = hid.HidDeviceFilter(vendor_id=self.vid, product_id=self.pid)
        devs = filt.get_devices()
        if not devs:
            raise RuntimeError(f"No HID device found for VID={self.vid:04x} PID={self.pid:04x}. Is the Titan Two connected?")
        self._dev = devs[0]
        self._dev.open()
        reports = self._dev.find_output_reports()
        if not reports:
            self._dev.close()
            raise RuntimeError("Titan Two has no output reports; cannot send.")
        self._out_report = reports[0]

    def close(self) -> None:
        if self._dev is not None:
            try:

                self._send_raw(cmd=CMD_DISARM)
            except Exception:
                pass
            try:
                self._dev.close()
            except Exception:
                pass
        self._dev = None
        self._out_report = None

    def __enter__(self) -> "TitanBridge":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _send_raw(self, cmd: int, lx: int = 0, ly: int = 0, rx: int = 0, ry: int = 0,
                  btn_lo: int = 0, btn_hi: int = 0, lt: int = 0, rt: int = 0) -> None:
        if self._out_report is None:
            raise RuntimeError("Bridge not open")
        data = [0] * 65

        data[0] = 0x00

        data[1] = PKT_MAGIC
        data[2] = cmd & 0xFF
        data[3] = lx & 0xFF
        data[4] = ly & 0xFF
        data[5] = rx & 0xFF
        data[6] = ry & 0xFF
        data[7] = btn_lo & 0xFF
        data[8] = btn_hi & 0xFF
        data[9] = lt & 0xFF
        data[10] = rt & 0xFF
        self._out_report.set_raw_data(data)
        self._out_report.send()

    def send(self, lx: float = 0, ly: float = 0, rx: float = 0, ry: float = 0,
             lt: float = 0, rt: float = 0, buttons: Iterable[str] = ()) -> None:
        """Send a controller state to the Titan Two.

        Sticks are in [-100, 100]. Triggers [0, 100]. Buttons is a set of names
        like {"A", "LB"}. Call this at least every 200 ms to stay "armed".
        """
        btn_lo = 0
        btn_hi = 0
        for name in buttons:
            up = name.upper()
            if up in BUTTONS_LO:
                btn_lo |= BUTTONS_LO[up]
            elif up in BUTTONS_HI:
                btn_hi |= BUTTONS_HI[up]
            else:
                raise ValueError(f"Unknown button name: {name!r}")
        self._send_raw(
            cmd=CMD_SET,
            lx=_clamp_stick(lx), ly=_clamp_stick(ly),
            rx=_clamp_stick(rx), ry=_clamp_stick(ry),
            btn_lo=btn_lo, btn_hi=btn_hi,
            lt=_clamp_trigger(lt), rt=_clamp_trigger(rt),
        )

    def disarm(self) -> None:
        self._send_raw(cmd=CMD_DISARM)

def tap(bridge: TitanBridge, button: str, duration_s: float = 0.15) -> None:
    """Press a button briefly and release."""
    bridge.send(buttons={button})
    time.sleep(duration_s)
    bridge.send()
