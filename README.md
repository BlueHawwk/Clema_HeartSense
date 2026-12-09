# HeartSense

Heart rate, steps per minute and activity from **four accelerometers in a vest**, without a chest strap and without any calibration to the wearer. The heartbeat is picked up mechanically (seismocardiography): every beat makes the chest wall vibrate, and the vest's LSM6DS3TR-C sensors feel it through the 10–80 Hz band. An ESP32 streams the sensors at 500 Hz; a Python app on the PC turns the stream into heart rate, confidence, steps and activity in real time.

![Live session compared with a Polar strap](docs/images/session_plot.png)

## Results
Mean absolute error against a Polar H9 chest strap (current hardware, ±4 g, sensors on the body):

| | Sitting | Standing | Walking | Fast walking | All |
|---|---|---|---|---|---|
| Test recordings R11–R16 (nothing tuned on them) | 1.2 | 2.7 | 2.2 | 1.6 | **2.1 BPM** |
| Previous algorithm on the same data | 1.2 | 3.1 | 18.8 | 11.0 | 10.1 BPM |

Live test (15.5 min, HR 75–149, sitting → walking → fast walking): **3.8 BPM** over all seconds with v6.1 (4.0 with v6), **2.3 BPM** over the 70% of the time the app marks as reliable. More in [`docs/results.md`](docs/results.md).

## Quick start
```
cd live
python -m pip install -r requirements.txt
python live_hr.py COM7 --polar            # Ctrl+C to stop -> sessions/session_*.csv
python plot_session.py sessions/session_20261207_211142.csv
```
No vest at hand: `python live_hr.py --replay <recording.csv> --speed 10`. Details: [`live/README.md`](live/README.md).

## Repository
| Folder | Content |
|---|---|
| [`live/`](live) | real-time app: streaming heart-rate engine, steps and activity, live window, session CSV, plotting, tests |
| [`firmware/`](firmware) | ESP32 firmware for the 4 sensors (current and archived version) |
| [`data/`](data) | all original recordings (17 ZIP archives, ~3 h, with Polar reference), manifest and checksums |
| [`research/`](research) | offline research: loader, ~50 algorithms benchmarked, experiments E01–E45, result tables, technical report |
| [`docs/`](docs) | hardware, algorithm description, results summary, [roadmap](docs/roadmap.md) |

## How it works (short)
- **Heart rate:** for each second, the last 10 s of the chest z axes are band-passed, turned into energy envelopes and autocorrelated; the single channel with the clearest heart rhythm (away from the step rhythm) is chosen, and a probabilistic tracker follows the HR between 40 and 200 BPM.
- **Confidence / reliable:** the tracker's probability mass within ±3 BPM; a reading is "reliable" when that is ≥ 0.35 and the steps do not dominate the rhythm.
- **Steps per minute:** the main rhythm of the 0.7–4 Hz acceleration magnitude, with a harmonic check.
- **Activity:** moving or not from the motion level; walking vs fast walking from intensity and step rate; sitting vs standing from the trunk tilt, measured against the upright posture learned while walking.

Full description: [`docs/algorithm.md`](docs/algorithm.md). Hardware and wiring: [`docs/hardware.md`](docs/hardware.md).

## Status and limits
Research prototype, **not a medical device**. Validated on recordings of 3 people; marching and HR above ~150 BPM have not yet been recorded with the current hardware. The algorithm (~3 M multiply-accumulates per second, < 100 kB RAM) is designed so it can later be ported to the ESP32 itself.
