# Hardware

## Sensors and controller
- 4 × **LSM6DS3TR-C** 6-axis IMU (only the accelerometer is used; gyroscope off).
- **ESP32** dev board, USB serial at **921600 baud**.
- Firmware: [`firmware/esp32_4_sensors`](../firmware/esp32_4_sensors).

## Wiring (software SPI)
Every sensor: VIN → 3V3, GND → GND, SCL → GPIO18 (SCK), DO → GPIO19 (MISO), SDA → GPIO23 (MOSI), and its own chip-select line:

| Slot | Name | CS pin | CSV columns | Placement |
|---|---|---|---|---|
| 1 | chest-1 | GPIO17 | `c1x c1y c1z` | chest, the sensor nearest the head |
| 2 | chest-2 | GPIO5 | `c2x c2y c2z` | chest, lowest |
| 3 | chest-3 | GPIO4 | `dx dy dz` | chest, between chest-1 and chest-2 |
| 4 | back | GPIO16 | `bx by bz` | back |

The third slot was called `device` until 2026-12 and was mounted on the electronics box; its CSV columns keep the old `d` prefix so that all recordings share one format.
The firmware of 2026-12 also swapped the CS pins of slots 2 and 3 (old: chest-2 = GPIO4, device = GPIO5).

Axes as mounted: **Y ≈ vertical** (gravity ≈ −9.8 m/s² on Y when standing), **Z ≈ perpendicular to the chest** (the axis that carries the heartbeat), X ≈ left–right.

## Sampling
- Each sensor runs at an output data rate of **6.66 kHz**; the firmware averages all new samples of a 2 ms period and prints **one CSV line every 2 ms (500 lines/s)**.
- Range **±4 g** (`CTRL1_XL = 0xA8`, 1.196 mm/s² per count) since 2026-12-04. Walking reached the ±2 g limit of the earlier firmware (`firmware/archive/4_sensors_v1_2g.ino`).
- Line format: `t_us,c1x,c1y,c1z,c2x,c2y,c2z,dx,dy,dz,bx,by,bz` in m/s² with 3 decimals; `t_us` is the scheduled output time in µs (uint32, wraps after ~71.6 min).
- A missing or lost sensor prints `0.000`; lines starting with `#` are status messages. Lost sensors are re-detected every ~10 s.

## Hardware history
| Period | Range | Mounting | Recordings |
|---|---|---|---|
| 2026-11-17 … 2026-12-03 | ±2 g | sensors over the shirt; `device` on the electronics box; back sensor often missing | R01–R10 |
| 2026-12-04 | ±4 g | all four sensors on the body, `device` between chest-1 and chest-2, back working | R11–R16 |
| 2026-12-07 | ±4 g | as above, `device` renamed chest-3, CS pins of slots 2/3 swapped | R17 (live) |

The new mounting is what made walking and fast walking work: at the same motion level the error is 2–5× smaller than on the old hardware (`research/results/reports/TECHNICAL_REPORT.md`, E42).

## Reference strap
A **Polar H9** chest strap (standard Bluetooth Heart Rate Service, 1 value/s, no RR intervals) is used only for evaluation. The final product does not need it.
