# HeartSense live

Real-time **heart rate**, **steps per minute** and **activity** (sitting, standing, walking, fast walking) from the
4-accelerometer vest, on a PC connected to the ESP32 over USB. A Polar strap can be connected over Bluetooth for comparison.

- Works for any wearer: no strap, no calibration, no training on the person.
- Runs heart-rate algorithm **v6.1**, which has the same accuracy as the research version: 2.1 BPM on the current
  hardware and 3.8 BPM in the 15-minute live session ([results](../docs/results.md)).
- Every second is saved to a CSV file, which can be turned into a figure afterwards.

![Live window](../docs/images/live_window.png)

---

## Quick start

Python 3.10 or newer is required.

```
python -m pip install -r requirements.txt
```

`bleak` is needed only for `--polar`.

1. Flash [`firmware/esp32_4_sensors`](../firmware/esp32_4_sensors). Close the Arduino Serial Monitor, because it blocks
   the port.
2. Start the app. The port is `COM7` on Windows, `/dev/ttyUSB0` on Linux and `/dev/cu.usbserial-*` on macOS.

   ```
   python live_hr.py COM7
   python live_hr.py COM7 --polar
   python live_hr.py COM7 --polar --raw
   ```

   - `--polar` adds a Polar H9/H10 strap over Bluetooth and shows the error live.
   - `--raw` also saves the raw 500 Hz stream, in the research recording format.

3. Stop with **Ctrl+C** in the terminal, or close the window. The session is saved as
   `sessions/session_YYYYmmdd_HHMMSS.csv` and a summary is printed.
4. Make a figure of the session:

   ```
   python plot_session.py sessions/session_20261207_211142.csv
   ```

**No hardware?** Replay a recording:

```
python live_hr.py --replay ../research/data/raw/live_20261207/raw_20261207_211142.csv --speed 10
python live_hr.py --replay recording.csv --speed 50 --nogui
```

`--nogui` prints to the console only.

### Options

| Option | Meaning |
|---|---|
| `port` / `--replay FILE` | serial port of the ESP32, or a recording to replay |
| `--speed X` | replay speed (1 = real time) |
| `--polar [NAME]` | connect a BLE heart-rate strap whose name contains NAME (default `Polar`) |
| `--raw` | live mode: also save `raw_*.csv` with every 500 Hz line, the strap value and the PC time |
| `--out DIR` | output folder (default `sessions/`) |
| `--nogui` | print one console line per second instead of opening the window |
| `--baud N` | serial speed (default 921600) |

Keys in the window set the `label` column, which is useful for later evaluation:

| Key | Label |
|---|---|
| `s` | sitting |
| `t` | standing |
| `w` | walking |
| `f` | fast walking |
| `m` | marching |
| `n` | none |

---

## How the data flows

```mermaid
flowchart TD
    ESP["ESP32 vest<br/>USB serial, 500 Hz"] --> SRC
    REP["Recording CSV<br/>--replay"] --> SRC
    POL["Polar strap<br/>BLE, --polar"] --> SRC
    SRC["sources.py<br/>reader threads: parse and check lines"] -->|"Shared.q (rows, strap value)"| SES
    SES["session.py · Session.feed()"] -->|"push(rows)"| ENG
    subgraph ENG["engine.py · HRv6Engine"]
        PRO["_process()<br/>2 ms grid, missing samples, filters,<br/>10 s envelope buffers"] -->|"once per second"| EST
        EST["_estimate()<br/>heart rate: ACF, channel choice, HMM"] --> ACT
        ACT["activity.py · update()<br/>steps, tilt, activity"]
    end
    ENG -->|"one result per second"| SES
    SES --> CSV[("sessions/session_*.csv")]
    SES --> GUI["display.py<br/>live window (or console line)"]
    CSV --> PLT["plot_session.py + plotting.py<br/>PNG figure after the session"]
```

### One cycle, step by step

The window's timer runs every 250 ms. With `--nogui`, the console loop in `live_hr.py` takes its place.

1. **[`sources.py`](heartsense_live/sources.py)** runs in background threads. The readers check each line: 13 numbers,
   all within ±4 g. Valid rows are put into the shared queue `Shared.q`. The Polar thread only updates the latest strap
   value.
2. **[`display.py`](heartsense_live/display.py) `update()`** takes everything waiting in the queue and passes each chunk
   to `Session.feed()`.
3. **[`session.py`](heartsense_live/session.py) `feed()`** hands the rows to the engine with `HRv6Engine.push()`.
4. **[`engine.py`](heartsense_live/engine.py)** works in two stages.
   - **`_process()`** runs on every chunk:
     - puts the samples on the 2 ms grid;
     - marks missing sensors and holds their last value;
     - filters the chest z axes (20–60 Hz, 30–80 Hz, 8-band filterbank, matched filter) and the motion band (0.7–4 Hz);
     - stores 50 Hz envelopes of the last 10 s.
   - **`_estimate()`** runs once per second and holds the **heart-rate algorithm**:
     - autocorrelation score of every channel for 40–200 BPM;
     - choice of the best channel away from the step rhythm;
     - for 10 s after a stop or a start, the last 8 s instead of 10 s (v6.1), to follow fast heart-rate changes;
     - step-rhythm penalty;
     - HMM tracker;
     - the `reliable` flag.
5. At the end of `_estimate()`, **[`activity.py`](heartsense_live/activity.py)** computes the activity, the steps per
   minute and the trunk tilt. It uses the motion band and the gravity vectors of the same 10 s. It does **not** use the
   heart-rate result.
6. The result goes back to `Session.feed()`. There it gets the strap value and the label, and is **written to the CSV at
   once** (one row, then flush).
7. `display.py` redraws the window: big number, activity, sensor dots and the last 5 minutes.

The engine restarts after a hole in the data longer than 0.1 s, and then needs 10 s of warm-up. The activity tracker
survives the restart and keeps the upright posture it has learned.

The algorithm is described in more detail in [`docs/algorithm.md`](../docs/algorithm.md).

---

## The window

- **Big number**: the heart rate.
  - Green: the estimate is reliable.
  - Amber: the estimate is uncertain, because steps hide the heartbeat or the tracker is not sure yet.
- **Activity line**: activity with steps per minute, confidence, motion level, trunk tilt and the channel in use.
- **Sensor dots**: green = data arriving, red = the sensor sends zeros (missing).
- **Panels**:
  - heart rate over the last 5 min (estimate, reliable seconds, strap);
  - steps per minute, with the activity as the background colour;
  - the raw heart signal of the last 5 s.

## Session CSV (one row per second)

| Column | Meaning |
|---|---|
| `time_s` | seconds since the first sample |
| `clock` | PC wall-clock time (ISO 8601) |
| `hr_bpm` | heart-rate estimate |
| `reliable` | 1 = the estimate is marked reliable |
| `confidence` | 0–1, probability mass within ±3 BPM |
| `source` | `scg` = measured from the heartbeat; `activity` = steps dominate and the value leans on an activity prior |
| `activity` | sitting, standing, walking, fast walking |
| `steps_per_min` | step rate (empty at rest) |
| `motion_ms2` | motion level, RMS of \|a\| 0.7–4 Hz |
| `tilt_deg` | trunk tilt used for sitting and standing |
| `polar_bpm` | strap value (empty without `--polar`) |
| `label` | key pressed in the window |
| `best_channel` | channel used for the heart rate this second |
| `dominance` | 0 = only heart rhythm, 1 = only step rhythm |

Example: [`examples/session_R17_replay.csv`](examples/session_R17_replay.csv) and
[its figure](examples/session_R17_replay_plot.png).

---

## Code layout

```
live_hr.py              entry point: arguments, source threads, window or console, Ctrl+C -> summary
plot_session.py         session CSV -> PNG figure
heartsense_live/
  __init__.py           package marker, version
  sources.py            serial reader, replay, Polar BLE (background threads, Shared queue)
  session.py            feeds the engine, keeps the history, writes the per-second CSV
  engine.py             streaming heart-rate algorithm v6.1
  activity.py           steps per minute, trunk tilt, sitting/standing/walking
  display.py            matplotlib live window
  plotting.py           figure of a saved session
  scg_template.npy      generic heartbeat template (matched filter)
tests/                  unit tests (synthetic signals + one real recording)
```

## Tests

```
python -m unittest discover -s tests -t . -v
```

Synthetic signals test the engine, the parser and the activity logic. If the recordings are extracted
(`python ../research/scripts/unpack_data.py`), the engine is also checked against the strap on a real sitting recording.
