# Algorithm

Everything here is computed once per second from the last 10 s of the 500 Hz stream. It is person-independent: no reference strap, no calibration session and no training on the wearer. Code: [`live/heartsense_live/engine.py`](../live/heartsense_live/engine.py) (heart rate) and [`live/heartsense_live/activity.py`](../live/heartsense_live/activity.py) (steps, activity). The research implementation of the same heart-rate algorithm is `research/src/bench/v61.py` (v6.1 = v6 `H3` + a shorter window after a change of motion); both give the same accuracy (2.25 vs 2.27 BPM on 11 recordings, E46).

## 1. Heart rate (algorithm v6.1)

The heart is visible as short vibrations ("clicks" of the valves) in the chest acceleration, mostly on the **z axis** (perpendicular to the chest), in the 10–80 Hz range. Steps are much stronger but mostly below 10 Hz, and they repeat at their own rhythm.

1. **Channels.** For chest-1, chest-2 and chest-3 (z axis): band-pass 20–60 Hz and 30–80 Hz, an 8-band filterbank between 10 and 240 Hz, and a **matched filter** with a generic heartbeat template (`scg_template.npy`, average shape from several recordings, not personal). Each channel becomes a 40 ms RMS energy envelope sampled at 50 Hz. The back sensor is not used: it does not see the heart and adds nothing to step detection.
2. **Periodicity score.** For every candidate HR from 40 to 200 BPM, the unbiased autocorrelation of the envelope at the beat period T, plus half of the value at 2T (subharmonic summation, against picking 2× HR) minus 0.3× the value at T/2 (YIN-style, against picking ½ HR).
3. **Motion.** The magnitude |a| band-passed at 0.7–4 Hz gives the motion level (RMS, m/s²) and its spectrum gives the step rhythm (cadence).
4. **Channel selection ("SQI switching").** In every window only **the single best channel** is used: the one with the highest score peak away from the step rhythm (±10% around 0.5×, 1× and 2× cadence). At rest (motion ≤ 0.3 m/s²) the choice is among 31 channels; when moving, among the 7 broadband ones (20–60, 30–80 Hz, matched filter). The chosen channel is shown as `best_channel`.
   **After a change of motion (v6.1).** When the 2 s motion level changes by more than a factor of e within 3 s (a stop or a start), steps 2 and 4 use the last **8 s** instead of 10 s for the next 10 s. The heart rate moves several BPM per second right after a stop or a start, and the shorter window follows it sooner. The field `short_window` shows when this is active.
5. **Step-rhythm penalty.** When moving, the score near the cadence harmonics is lowered (0.7), because a step rhythm looks exactly like a heartbeat rhythm.
6. **Tracking.** A hidden-Markov tracker on the 40–200 BPM grid accumulates evidence over time: HR may drift by about 1.5 BPM/s at rest and 3 BPM/s when moving, with a small chance of a jump. The output is the most probable HR.
7. **When steps dominate.** "Dominance" D = how much of the strongest periodicity sits on the step rhythm (0 = only heart, 1 = only steps). If D > 0.7 a second tracker also uses a weak activity prior (110 BPM + a personal offset learned from moments when the heart was measured clearly). These seconds are marked `source = activity`.

### Confidence and the reliable flag
- **Confidence** (`conf`, 0–1) = the share of the tracker's probability mass within ±3 BPM of the reported value. 0.7 means "70% sure the HR is within 3 BPM of this number". It grows when several seconds in a row agree and drops after a sudden change or when the evidence is weak.
- **Reliable** = `D ≤ 0.6` **and** `conf ≥ 0.35`, i.e. the heart rhythm is not hidden by the steps and the tracker is sure enough. The live window shows the number in green when reliable and amber otherwise.
- Effect on the data: on the new hardware the reliable seconds have MAE 1.6 BPM and cover 93% of the time; in the live session 2.3 BPM over 70% of the time. Wrong readings (> 10 BPM off) carrying the reliable flag are below 1% of the time on the old hardware.
- After switching on (or after a > 0.1 s gap in the data) there is a 10 s warm-up; at rest the first reliable value usually comes after ~14 s.

## 2. Steps per minute
1. The |a| signal at 0.7–4 Hz from the chest sensors, last 10 s, power spectrum on the 40–200 /min grid.
2. The strongest peak is the step rhythm, with an **octave check**: a peak above 150 /min whose half is also strong (> 0.4 of the peak) is a harmonic, so it is halved; a peak below 70 /min whose double is strong is a stride (two steps), so it is doubled.
3. The value shown is the **median of the last 5 s**. Steps are only reported while moving (motion > 0.3 m/s²).

On the 2026-12 recordings normal walking gave ~85–95 steps/min and the fast walk in the live session ~115–120.

## 3. Activity
Labels: **sitting**, **standing**, **walking**, **fast walking**.

1. **Moving or not**: motion > 0.3 m/s² (the same gate the heart-rate algorithm uses).
2. **Walking vs fast walking**: fast if motion ≥ 1.7 m/s² **or** steps ≥ 110 /min. On the recordings fast walking had a similar step rate (96–100) but clearly stronger motion (1.8–2.2 vs 0.8–1.5 m/s²), so intensity separates them better than step rate alone.
3. **Sitting vs standing** (at rest): **trunk tilt** from gravity. The mean acceleration of each chest sensor over the window is the gravity direction. The "upright" direction of every sensor is learned automatically while the person walks (70–140 steps/min; people walk upright), as a slow average (τ = 30 s). At rest, the mean angle to that upright direction > 12° → sitting (the trunk leans back), otherwise standing. Before 10 s of walking have been seen, the angle is measured against the sensor's own −Y axis (mounted vertically) with a 20° threshold.
4. The label is the **majority of the last 5 s**, so it does not flicker.

Accuracy: sitting/standing 94–100% on R07, R08, R14 and R15; concatenations of sitting + standing + walking recordings 86–92% overall. Walking is recognised on the new hardware; on the oldest recording R01 the motion was so weak (≈ 0.30 m/s²) that walking is missed.

**Limits:** a chest sensor sees the trunk, not the legs. Sitting perfectly upright looks like standing, and marching in place is reported as walking.

## 4. Live data handling
- A sensor whose three axes are exactly `0.000` is treated as missing (firmware convention), not as a value.
- Lost lines shorter than 0.1 s are filled on the 2 ms grid as missing samples; a longer gap restarts the estimator (activity posture reference is kept).
- The ESP32 `t_us` counter wraps after 2³² µs (~71.6 min); this is handled.
- The estimate describes the last 10 s, so it trails the strap by about 3 s; error metrics compare with the strap value 3 s earlier.
