"""Data sources running in background threads: ESP32 serial stream, recording replay, Polar strap over BLE.

All sources put (rows, polar_per_row | None) into Shared.q, where rows is an (n, 13) float array
[t_us, c1x..bz] in m/s^2 (firmware format).
"""
from __future__ import annotations

import collections
import queue
import time
from pathlib import Path

import numpy as np

ACC = ["c1x", "c1y", "c1z", "c2x", "c2y", "c2z", "dx", "dy", "dz", "bx", "by", "bz"]
MAX_ABS = 41.0                                   # beyond +-4 g -> garbled line
HR_MEASUREMENT_UUID = "00002a37-0000-1000-8000-00805f9b34fb"


class Shared:
    """State shared between the source threads and the main (display) thread."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.msgs = collections.deque(maxlen=8)
        self.polar = None
        self.polar_t = 0.0
        self.label = "none"
        self.stop = False
        self.done = False
        self.bad_lines = 0

    def polar_now(self, max_age_s=5.0):
        return self.polar if (self.polar is not None and time.time() - self.polar_t < max_age_s) else None


def parse_line(ln: bytes):
    """One firmware line -> list of 13 floats, 'msg' for '#' messages / header, or None if garbled."""
    ln = ln.strip()
    if not ln or ln.startswith(b"t_us"):
        return "msg"
    if ln[:1] == b"#":
        return "msg"
    p = ln.split(b",")
    if len(p) < 13:
        return None
    try:
        v = [float(x) for x in p[:13]]
    except ValueError:
        return None
    if max(abs(x) for x in v[1:]) > MAX_ABS:
        return None
    return v


def serial_reader(port: str, baud: int, sh: Shared, raw_path: Path | None = None):
    """Read the ESP32 stream. Optionally mirror it to a raw CSV in the research recording format."""
    import serial
    try:
        ser = serial.serial_for_url(port, baud, timeout=0.05)     # COM7, /dev/ttyUSB0 or a pyserial URL
    except Exception as e:                                         # noqa: BLE001
        sh.msgs.append(f"cannot open {port}: {e}")
        sh.done = True
        return
    raw = None
    if raw_path is not None:
        raw = open(raw_path, "w", buffering=1 << 16, encoding="utf-8")
        raw.write("t_us," + ",".join(ACC) + ",label,polar_bpm,pc_time\n")
    sh.msgs.append(f"connected to {port}")
    buf = b""
    try:
        while not sh.stop:
            buf += ser.read(16384)
            lines = buf.split(b"\n")
            buf = lines[-1]
            rows, now, pol = [], time.time(), sh.polar_now()
            for ln in lines[:-1]:
                v = parse_line(ln)
                if v == "msg":
                    if ln.strip()[:1] == b"#":
                        sh.msgs.append(ln.strip().decode(errors="replace"))
                    continue
                if v is None:
                    sh.bad_lines += 1
                    continue
                rows.append(v)
                if raw is not None:
                    raw.write(ln.strip().decode() + f",{sh.label},{'' if pol is None else pol},{now:.4f}\n")
            if rows:
                sh.q.put((np.array(rows), None))
    except Exception as e:                                         # noqa: BLE001  (e.g. cable unplugged)
        sh.msgs.append(f"serial error: {e}")
        print(f"serial error: {e}")
    finally:
        ser.close()
        if raw is not None:
            raw.close()
        sh.done = True


def replay_reader(path: Path, speed: float, sh: Shared):
    """Replay a recording (research format, or a raw file saved with --raw) at `speed` x real time."""
    try:
        _replay(path, speed, sh)
    except Exception as e:                                         # noqa: BLE001
        sh.msgs.append(f"replay error: {e}")
        print(f"replay error: {e}")
    finally:
        sh.done = True


def _replay(path: Path, speed: float, sh: Shared):
    import pandas as pd
    d = pd.read_csv(path, low_memory=False).dropna(subset=ACC)
    t = pd.to_numeric(d["t_us"], errors="coerce").to_numpy(float)
    rows = np.column_stack([t, d[ACC].to_numpy(float)])
    polar = pd.to_numeric(d["polar_bpm"], errors="coerce").to_numpy(float) if "polar_bpm" in d else None
    sh.msgs.append(f"replay {Path(path).name} ({len(rows) / 500:.0f} s, x{speed:g})")
    step, t0 = 50, time.time()                                     # 0.1 s of data per chunk
    for a in range(0, len(rows), step):
        if sh.stop:
            break
        due = t0 + (a / 500.0) / speed
        while not sh.stop and (wait := due - time.time()) > 0:
            time.sleep(min(0.02, wait))
        sh.q.put((rows[a:a + step], None if polar is None else polar[a:a + step]))
    sh.msgs.append("end of file")


def polar_reader(name_hint: str, sh: Shared):
    """Heart rate from a Polar H9/H10 (standard BLE Heart Rate Service, used only for comparison). Reconnects."""
    try:
        import asyncio
        from bleak import BleakClient, BleakScanner
    except ImportError:
        sh.msgs.append("Polar: package 'bleak' not installed")
        return

    def on_hr(_, data: bytearray):
        sh.polar = int.from_bytes(data[1:3], "little") if data[0] & 1 else data[1]
        sh.polar_t = time.time()

    async def run():
        while not sh.stop:
            sh.msgs.append("Polar: scanning...")
            dev = await BleakScanner.find_device_by_filter(
                lambda d, ad: bool(d.name) and name_hint.lower() in d.name.lower(), timeout=15)
            if dev is None:
                sh.msgs.append("Polar: not found, retrying")
                continue
            try:
                async with BleakClient(dev) as cl:
                    sh.msgs.append(f"Polar: connected ({dev.name})")
                    await cl.start_notify(HR_MEASUREMENT_UUID, on_hr)
                    while not sh.stop and cl.is_connected:
                        await asyncio.sleep(0.5)
            except Exception as e:                                 # noqa: BLE001
                sh.msgs.append(f"Polar: disconnected ({e.__class__.__name__})")
                await asyncio.sleep(2)

    asyncio.run(run())
