# Roadmap: where there is still room to improve

Status on 2026-12-09. This document combines our own measurements with a web search of the literature and sensor
datasheets. Every claim about our system is backed by a script in `research/`, and every external claim has a link.

## 1. Where we are

| | Value |
|---|---|
| Accuracy, current hardware (R11–R16) | **2.07 BPM** (sitting 1.2, standing 2.7, walking 2.2, fast walking 1.6) |
| Accuracy, live session (R17, 15 min) | **4.0 BPM**; 2.3 BPM on the 70% of the time marked reliable |
| Methods tested against v6 | 92 variants from the literature and our own ideas, plus 6 uses of the back sensor; none is better ([details](../research/docs/FULL_IMPLEMENTATIONS.md)) |
| Sensors needed | 2 chest sensors (top + middle) are within 0.15 BPM of 3 sensors; 1 sensor loses up to 1.3 BPM live |

**Where the remaining error is:**
- Repeated stop/start with the heart rate jumping 80 ↔ 115 BPM within seconds: most of the live error is in the first
  ~6 minutes of R17.
- Marching and fast walking with HR > 140 on the old hardware: 10–17 BPM. The new hardware has **no recordings of
  these activities yet**.
- Reliable time in the live session is only 70%, against 93% on R11–R16.
- The new-hardware data cover one day and probably one person.

## 2. What we measured for this roadmap

| Question | Answer | How |
|---|---|---|
| Is accelerometer noise what limits us? | **No.** At rest the heart signal in the 20–60 Hz band is 60–100 mm/s² RMS on the chest. The LSM6DS3TR-C noise is about 6 mm/s² in that band (90 µg/√Hz, [ST datasheet](https://docs.arduino.cc/resources/datasheets/LSM6DS3-datasheet.pdf)), about 20 dB below. While moving, the problem is motion artefacts, not sensor noise | Welch spectra of R07, R11, R14, R15 |
| Does the gyroscope (gyrocardiography) help? | **Not on the data we have.** On R03, the only recording with the gyroscope on (old hardware, over the shirt), the gyro channels hit the heart rate less often than the accelerometer (moving: ≤ 4% vs 9–18%). Adding them to v6 made marching worse (13.0 → 23.8 BPM) | `research/experiments/runners/probe_gyro_r03.py` |
| Does the back sensor help? | **No.** See [FULL_IMPLEMENTATIONS.md](../research/docs/FULL_IMPLEMENTATIONS.md), "Back sensor revisited" | `f42_back_sensor.py` |

## 3. Hardware: a better or cheaper accelerometer?

Because the sensor noise is about 10× below the heart signal, **a lower-noise accelerometer would not make the heart
rate noticeably better**. The levers that matter are mechanical:
- good contact with the skin;
- a firm strap;
- a small, rigid housing;
- placement close to the sternum.

The literature agrees that placement changes the SCG waveform strongly, and there is no standard position
([sensor positioning study](https://www.iris.unicampus.it/retrieve/93d88e15-30cf-4eb4-8abf-eb8c59f0d478/Waveform_Similarity_Analysis_using_Graph_Mining_for_the_Optimization_of_Sensor_Positioning_in_Wearable_Seismocardiography.pdf)).
A chest e-tattoo placed near the xiphoid process reported better signal quality during walking
([NSF PAR](https://par.nsf.gov/servlets/purl/10636253)).

| Part | Acc. noise [µg/√Hz] | Gyro | Price (1 pc, snapshot) | Verdict |
|---|---|---|---|---|
| **LSM6DS3TR-C** (now) | 90 | yes | a few USD | good enough; keep it |
| TDK **ICM-42688-P** | 65 (X/Y), 70 (Z) ([TDK](https://invensense.tdk.com/products/icm-42688-p/)) | yes | ~3–7 USD ([Digi-Key](https://www.digikey.com/en/products/detail/tdk-invensense/ICM-42688-P/10824934)) | a little quieter, same price class: a sensible alternative if supply or price matters |
| ST **LSM6DSV16X** | 60 ([ST](https://www.st.com/en/mems-and-sensors/lsm6dsv16x.html)) | yes | a few USD | same class; newer, lower power |
| ST **LSM6DSV16BX** | **20** on a separate "audio" channel, > 1 kHz bandwidth ([ST](https://www.st.com/en/mems-and-sensors/lsm6dsv16bx.html)) | yes | a few USD | the most interesting option for future **heart sounds** (S1/S2) and beat timing; the TDM output needs firmware work and is poorly documented ([ST forum](https://stcommunity.st.com/t5/mems-sensors/lsm6dsv16bx-lsm6dsv16x-channel-comparison-and-tdm-interface/td-p/901509)) |
| ST **IIS3DWB** | 75 (X/Y), 110 (Z) ([datasheet](https://www.st.com/resource/en/datasheet/iis3dwb.pdf)) | no | ~10–15 USD | vibration sensor up to 6 kHz; no benefit for heart rate |
| ADI **ADXL355** | 22.5 ([ADI](https://www.analog.com/en/products/adxl355.html)) | no | ~60–90 USD ([Digi-Key](https://www.digikey.sg/en/products/detail/analog-devices-inc/ADXL355BEZ/6557314)) | the low-noise choice of research patches ([example](https://www.scitepress.org/publishedPapers/2023/116637/pdf/index.html)); for us **20× the price for no measured gain** |

**Recommendation:** keep the LSM6DS3TR-C class of sensor. The money and effort are better spent on:
- reducing the vest to **2 sensors** (top + middle);
- the mounting: on the skin, firmly strapped, close to the sternum.

Switch to the ICM-42688-P or the LSM6DSV16X only for availability, power or price. The LSM6DSV16BX is the one part
worth a prototype if heart sounds or beat-to-beat timing become a goal.

## 4. Algorithms: what is still worth testing

All literature methods we found are already implemented and none beats v6. The open directions are below, from the
largest expected value.

1. **Fast transitions (stop/start).** This is the largest share of the live error.
   - Today the tracker smooths the heart rate, and after a stop it follows the drop slowly.
   - Idea: detect a change of motion level (change-point) and widen the tracker's transition model for a few seconds
     after it.
   - This needs no new data: R17 has many such moments.
2. **Calibrated confidence ("pewność").** The `reliable` flag is a fixed threshold.
   - Next step: check calibration, i.e. whether a confidence of 0.8 really means 80% of seconds within ±5 BPM. Use
     reliability diagrams per motion level.
   - Then make the threshold motion-dependent, or show an error bar (e.g. "92 ± 4") instead of a yes/no flag.
   - A template-distance quality index for SCG is described in the literature
     ([Zia et al., unified SCG quality framework](https://vufind-test.katalog.k.utb.cz/SummonRecord/FETCH-LOGICAL-c447t-58608c18414c7cf6eacc01fe01e32cadadf9429338c6fec4b65d1910f234a77f3);
     our DTW-SQI re-implementation F22 tied v6 on accuracy). Its value may lie in confidence rather than in accuracy.
3. **Beat-level output.** Use beat detection with a template on top of v6's heart rate to give inter-beat intervals.
   This would add HRV and a second, independent check of the rate. It needs a reference with RR intervals: the Polar
   **H10** provides them, the H9 does not.
4. **Pending candidate F31** (v6 + cepstrum while moving). It helps marching and fast walking on the data it was
   tuned on. New marching and fast-walking recordings on the new hardware decide it; the code is ready
   (`research/experiments/runners/fusion_v6_cepstrum.py`).
5. **Gyroscope on the body.** The literature reports that combining SCG and GCG can help
   ([Sci. Rep. 2017](https://www.nature.com/articles/s41598-017-07248-y); [review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10485384)),
   but our only gyro recording (R03, over the shirt) was negative.
   - The gyro is already in the LSM6DS3TR-C, so testing it again costs only a firmware flag and one recording with
     the sensors on the body.
   - Low priority, but cheap.

Not worth repeating: back sensor, step-template subtraction, RLS/NLMS references, spectral subtraction, parameter
re-tuning (twice overfitted), neural networks (excluded from the product by decision).

## 5. Data: the biggest lever

Each item below either decides a pending question or measures a weak spot directly:

| Recording | Why |
|---|---|
| Marching, fast walking, light jogging, HR > 140, new hardware | the weakest activities have never been measured on the new hardware; decides F31 |
| 2–3 more people, same protocol | today the new hardware is tested on probably one person |
| Polar H10 instead of H9 | RR intervals enable beat-level evaluation (item 4.3) |
| Repeated stop/start sequences | the largest live error (item 4.1) |
| One session with the gyro on and the sensors on the body | closes item 4.5 |
| Sensor positions photographed or measured; check the R17 CS-pin swap | needed before the hardware is reduced to 2 sensors |

## 6. Product path

1. **C port for the ESP32.** About 3 million operations per second and about 100 KB of RAM, roughly 10% of one core.
   The plan: C code, a float32 check, and a bit-exact comparison with Python on the recordings.
2. **2-sensor vest** (top + middle chest), after the position check above.
3. **BLE output** of heart rate, confidence and activity from the ESP32 instead of USB to a PC.
