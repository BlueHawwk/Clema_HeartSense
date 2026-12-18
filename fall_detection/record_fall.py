"""
record_fall.py - record the 4_sensors_fall.ino stream to a CSV and tag what you are doing with a key.

    pip install pyserial
    python record_fall.py COM5 --out vest_run1.csv          (Linux/Mac: /dev/ttyUSB0)

With 4_sensors_fall.ino or fall_live.ino. fall_live.ino also prints "#EVT,..." lines (on-board detector); they go to <name>_events.csv.
Output columns: t_us,c1x,c1y,c1z,c2x,c2y,c2z,dx,dy,dz,bx,by,bz,label,sec     (m/s^2, 500 lines/s, like record_4.py)
Press a key (no Enter on Windows) to switch the label; it stays until the next key. Press q to stop.
Do a short rest (key 0) between activities so the analysis can see where one ends.
Edit KEYS below for your own activity list.
"""
import argparse
import os
import sys
import threading
import time

import serial

KEYS = {
    "0": "rest", "1": "stand", "2": "walk", "3": "walk_fast", "4": "stairs_up", "5": "stairs_down",
    "6": "squat_kneel", "7": "bend", "8": "carry_load", "9": "step_down", "s": "sit", "r": "run_short",
    "h": "tool_vibration", "c": "ladder", "t": "vest_on_table", "d": "vest_dropped", "f": "mannequin_drop",
}

ap = argparse.ArgumentParser()
ap.add_argument("port")
ap.add_argument("--out", default="vest_run.csv")
ap.add_argument("--baud", type=int, default=921600)
a = ap.parse_args()

state = {"label": "rest", "quit": False}


def key_loop():
    if os.name == "nt":
        import msvcrt
        while not state["quit"]:
            if msvcrt.kbhit():
                set_key(msvcrt.getwch())
            time.sleep(0.02)
    else:                                   # Linux/Mac: type the key and press Enter
        for line in sys.stdin:
            for ch in line.strip():
                set_key(ch)


def set_key(ch):
    if ch == "q":
        state["quit"] = True
    elif ch in KEYS:
        state["label"] = KEYS[ch]
        print(f"\n>> label: {KEYS[ch]}")


print("keys: " + "  ".join(f"{k}={v}" for k, v in KEYS.items()) + "  q=quit")
threading.Thread(target=key_loop, daemon=True).start()
ser = serial.Serial(a.port, a.baud, timeout=1)
f = open(a.out, "w")
ev_name = os.path.splitext(a.out)[0] + "_events.csv"      # lines "#EVT,..." from fall_live.ino (on-board detector)
fe = open(ev_name, "w")
fe.write("trig_t_us,peak_g,logit,fall,label\n")
n_ev = 0
f.write("t_us,c1x,c1y,c1z,c2x,c2y,c2z,dx,dy,dz,bx,by,bz,label,sec\n")
t0 = None
n = bad = 0
last = time.time()
last_n = 0
try:
    while not state["quit"]:
        raw = ser.readline().decode("ascii", errors="ignore").strip()
        if not raw:
            continue
        if raw.startswith("#EVT,"):
            p = raw.split(",")
            if len(p) == 5:
                fe.write(f"{p[1]},{p[2]},{p[3]},{p[4]},{state['label']}\n")
                fe.flush()
                n_ev += 1
                print(f"\n>> board event: peak {p[2]} g, logit {p[3]}, {'FALL' if p[4] == '1' else 'no fall'}")
            continue
        if raw.startswith("#"):
            print(raw)
            continue
        if raw.startswith("t_us"):
            continue
        p = raw.split(",")
        if len(p) != 13:
            bad += 1
            continue
        try:
            t = int(p[0])
            bz = float(p[10]), float(p[11]), float(p[12])
        except ValueError:
            bad += 1
            continue
        if t0 is None:
            t0 = t
        f.write(f"{raw},{state['label']},{(t - t0) / 1e6:.3f}\n")
        n += 1
        now = time.time()
        if now - last >= 2:
            norm = (bz[0] ** 2 + bz[1] ** 2 + bz[2] ** 2) ** 0.5
            print(f"\r{state['label']:>14s}  {(n - last_n) / (now - last):5.0f} lines/s  back norm {norm:6.2f} m/s2  total {n}  bad {bad}", end="")
            last, last_n = now, n
            f.flush()
except KeyboardInterrupt:
    pass
f.close()
fe.close()
print(f"\nsaved {n} lines to {a.out} and {n_ev} board events to {ev_name}")
