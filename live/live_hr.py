"""Live heart rate, steps and activity from the HeartSense vest.

Examples
  python live_hr.py COM7                         live from the ESP32 (firmware/esp32_4_sensors)
  python live_hr.py COM7 --polar                 + Polar H9/H10 strap over Bluetooth for comparison
  python live_hr.py COM7 --raw                   also keep the raw 500 Hz stream (research recording format)
  python live_hr.py --replay recording.csv       replay a recording in real time (no hardware needed)
  python live_hr.py --replay recording.csv --speed 20 --nogui

Stop with Ctrl+C (or close the window). The per-second session CSV is written to --out (default: sessions/)
and can be turned into a figure with plot_session.py.
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
from pathlib import Path

from heartsense_live import display
from heartsense_live.session import Session, console_line, default_session_path
from heartsense_live.sources import Shared, polar_reader, replay_reader, serial_reader


def run_console(sh: Shared, ses: Session):
    try:
        while not (sh.done and sh.q.empty()) and not sh.stop:
            try:
                rows, pol = sh.q.get(timeout=0.5)
            except queue.Empty:
                continue
            for r in ses.feed(rows, pol, sh):
                print(console_line(r), flush=True)
    except KeyboardInterrupt:
        pass
    sh.stop = True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("port", nargs="?", help="serial port of the ESP32, e.g. COM7 or /dev/ttyUSB0")
    src.add_argument("--replay", type=Path, help="replay a recording CSV instead of a serial port")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor (default 1 = real time)")
    ap.add_argument("--polar", nargs="?", const="Polar", default=None, metavar="NAME",
                    help="connect a heart-rate strap over BLE whose name contains NAME (default 'Polar')")
    ap.add_argument("--raw", action="store_true", help="live mode: also save the raw 500 Hz stream")
    ap.add_argument("--out", type=Path, default=Path("sessions"), help="output folder (default: sessions/)")
    ap.add_argument("--nogui", action="store_true", help="print one line per second instead of the window")
    ap.add_argument("--snapshot", type=Path, help=argparse.SUPPRESS)     # tests: save the window at the end of a replay
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:                                                     # noqa: BLE001
        pass

    sh = Shared()
    csv_path = default_session_path(a.out)
    if a.replay is not None:
        threading.Thread(target=replay_reader, args=(a.replay, a.speed, sh), daemon=True).start()
    else:
        raw = csv_path.with_name(csv_path.name.replace("session_", "raw_")) if a.raw else None
        threading.Thread(target=serial_reader, args=(a.port, a.baud, sh, raw), daemon=True).start()
    if a.polar:
        threading.Thread(target=polar_reader, args=(a.polar, sh), daemon=True).start()
    ses = Session(csv_path)
    print(f"session file: {csv_path}  (stop with Ctrl+C)")
    try:
        if a.nogui:
            run_console(sh, ses)
        else:
            display.run(sh, ses, a.replay.name if a.replay else a.port, a.snapshot)
    finally:
        sh.stop = True
        ses.close()
        print("\n" + ses.summary())
        if ses.res:
            print(f"figure: python plot_session.py {csv_path}")


if __name__ == "__main__":
    main()
