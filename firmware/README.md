# Firmware

| Folder / file | Description |
|---|---|
| [`esp32_4_sensors/esp32_4_sensors.ino`](esp32_4_sensors/esp32_4_sensors.ino) | **Current firmware** (2026-12): 4 × LSM6DS3TR-C, ±4 g, 500 lines/s, sensors chest-1 / chest-2 / chest-3 / back |
| [`archive/4_sensors_v1_2g.ino`](archive/4_sensors_v1_2g.ino) | Earlier version (±2 g, slot 3 called `device`, CS chest-2 = GPIO4, device = GPIO5), used for recordings R01–R16 (R11–R16 with the range switched to ±4 g) |

## Build and flash (Arduino IDE or arduino-cli)
- Board: any ESP32 dev board (`esp32:esp32:esp32`), ESP32 Arduino core 2.x or 3.x.
- Open `esp32_4_sensors/esp32_4_sensors.ino`, select the COM port, upload.
- Close the Serial Monitor afterwards: it keeps the port busy and the live app cannot open it.

```
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/esp32_4_sensors
arduino-cli upload  --fqbn esp32:esp32:esp32 -p COM7 firmware/esp32_4_sensors
```

## Wiring
Shared: SCK = GPIO18, MISO = GPIO19, MOSI = GPIO23. Chip selects: chest-1 = GPIO17, chest-2 = GPIO5, chest-3 = GPIO4, back = GPIO16. Placement and axes: [`docs/hardware.md`](../docs/hardware.md).

## Output
921600 baud, one line every 2 ms:
```
t_us,c1x,c1y,c1z,c2x,c2y,c2z,dx,dy,dz,bx,by,bz
```
m/s² with 3 decimals; the `d*` columns are chest-3 (the column names are kept for compatibility with all recordings). A missing sensor prints `0.000`; lines starting with `#` are status messages (sensor found / lost). Lost sensors are re-detected every ~10 s.

## Settings (top of the file)
| Define | Default | Meaning |
|---|---|---|
| `OUTPUT_PERIOD_US` | 2000 | output period; 2000 µs = 500 Hz (the algorithm expects 500 Hz) |
| `CTRL1_XL_VALUE` / `MMS2_PER_COUNT` | `0xA8` / `1.196f` | ±4 g. For ±2 g use `0xA0` / `0.598f`. **Always change both together** |
| `CS_PINS`, `ROLE` | see above | chip-select pin and name of each slot |
| `BAUD` | 921600 | serial speed (the live app's `--baud` must match) |
