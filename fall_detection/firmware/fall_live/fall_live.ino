#include <Arduino.h>
#include "soc/soc.h"
#include "soc/gpio_reg.h"
#include "fall_core.h"      // streaming stage 1 + stage 2 (put fall_core.h, stage2.h, stage2_model.h in the sketch folder)

// LIVE VERSION of 4_sensors_fall.ino: same raw CSV stream as before (500 lines/s) and, inside the board, the two-stage fall
// detector (fall_core.h) running on the BACK sensor. Nothing is alarmed: every finished trigger window prints one extra line
//     #EVT,trig_t_us,peak_g,logit,fall      (fall = 1: stage 2 says fall)
// record_fall.py stores these lines in <name>_events.csv; analyze_recording.py --events compares them with the PC analysis.
// The on-board LED (GPIO 2) lights for 2 s when stage 2 says fall.
//
// Four LSM6DS3TR-C on an ESP32 -> CSV lines on the USB serial port, for record_4.py.
// FALL VERSION: accelerometer range is set per sensor (see CTRL1_XL_VALUE below). Only that part differs from 4_sensors.ino.
// Same fast software SPI and detection as 4_sensors_detect / 4_sensors_test.
//
// Each sensor is read at 6.66 kHz (only when it has new data). Every OUTPUT_PERIOD_US
// the readings of that period are averaged and ONE line is printed:
//     t_us,c1x,c1y,c1z,c2x,c2y,c2z,dx,dy,dz,bx,by,bz        (m/s^2, 3 decimals)
// 2000 us = 500 lines/s (the same rate as your earlier recordings).
// Lines starting with '#' are messages (sensor found/lost); the recorder skips them.
// A sensor that is missing or lost prints 0.000 in its columns.
//
//   Shared lines:  SCK = GPIO18   MISO = GPIO19   MOSI = GPIO23
//   Chip selects:  chest-1 = GPIO17   chest-2 = GPIO4   device = GPIO5   back = GPIO16

#define PIN_SCK  18
#define PIN_MISO 19
#define PIN_MOSI 23

#define SENSOR_COUNT 4
const char*   ROLE[SENSOR_COUNT]    = {"chest-1", "chest-2", "device", "back"};
const uint8_t CS_PINS[SENSOR_COUNT] = {17, 4, 5, 16};

#define BACK_IDX 3                     // index of the "back" sensor in ROLE[]
#define LED_PIN  2                     // on-board LED of most ESP32 dev boards

#define BAUD             921600
#define OUTPUT_PERIOD_US 2000          // 2000 = 500 Hz, 1000 = 1000 Hz (needs ~110 B/line: fine up to ~800 lines/s at 921600)

// Accelerometer range PER SENSOR (CTRL1_XL = 0xA0 | FS_XL<<2, ODR stays 6.66 kHz).
//   +-2 g : 0xA0, 0.598 mm/s^2 per count   (finest resolution: use for SCG / heart rate)
//   +-4 g : 0xA8, 1.197 mm/s^2 per count
//   +-8 g : 0xAC, 2.394 mm/s^2 per count
//   +-16 g: 0xA4, 4.788 mm/s^2 per count   (falls: impacts do not clip)
// The output is always in m/s^2, so the host software does not need to know the range.
// Default for fall work: chest-1, chest-2 and device stay at +-2 g, the back sensor is +-16 g.
const uint8_t CTRL1_XL_VALUE[SENSOR_COUNT] = {0xA0, 0xA0, 0xA0, 0xA4};
const float   MMS2_PER_COUNT[SENSOR_COUNT] = {0.598f, 0.598f, 0.598f, 4.788f};
const char*   RANGE_TXT[SENSOR_COUNT]      = {"+-2 g", "+-2 g", "+-2 g", "+-16 g"};

#define REG_WHO_AM_I   0x0F
#define REG_CTRL1_XL   0x10
#define REG_CTRL2_G    0x11
#define REG_CTRL3_C    0x12
#define REG_CTRL4_C    0x13
#define REG_STATUS_REG 0x1E
#define REG_OUTX_L_XL  0x28

#define SCK_MASK  (1UL << PIN_SCK)
#define MISO_MASK (1UL << PIN_MISO)
#define MOSI_MASK (1UL << PIN_MOSI)
#define GPIO_HIGH(mask) REG_WRITE(GPIO_OUT_W1TS_REG, mask)
#define GPIO_LOW(mask)  REG_WRITE(GPIO_OUT_W1TC_REG, mask)
#define GPIO_READ(mask) ((REG_READ(GPIO_IN_REG) & mask) != 0)

bool     sensorUp[SENSOR_COUNT];
uint8_t  badReads[SENSOR_COUNT];
int32_t  sum[SENSOR_COUNT][3];
uint16_t cnt[SENSOR_COUNT];
uint32_t startUs, nextOut;
uint32_t lines = 0;
FallDet det;                           // detector state (about 7.5 kB, static)
float   decSum[3];                     // five 500 Hz lines -> one 100 Hz sample
uint8_t decN = 0;
uint32_t ledOffAt = 0;

inline void selectSensor(uint8_t i)   { GPIO_LOW(1UL << CS_PINS[i]); }
inline void deselectSensor(uint8_t i) { GPIO_HIGH(1UL << CS_PINS[i]); }

inline uint8_t spiTransferFast(uint8_t data) {
  uint8_t received = 0;
  for (uint8_t mask = 0x80; mask; mask >>= 1) {
    GPIO_LOW(SCK_MASK);
    if (data & mask) GPIO_HIGH(MOSI_MASK); else GPIO_LOW(MOSI_MASK);
    GPIO_HIGH(SCK_MASK);
    received <<= 1;
    if (GPIO_READ(MISO_MASK)) received |= 1;
  }
  GPIO_LOW(SCK_MASK);
  return received;
}

uint8_t readRegister(uint8_t i, uint8_t reg) {
  selectSensor(i);
  spiTransferFast(reg | 0x80);
  uint8_t v = spiTransferFast(0x00);
  deselectSensor(i);
  return v;
}

void writeRegister(uint8_t i, uint8_t reg, uint8_t value) {
  selectSensor(i);
  spiTransferFast(reg & 0x7F);
  spiTransferFast(value);
  deselectSensor(i);
}

bool detectAndInit(uint8_t i) {
  if (readRegister(i, REG_WHO_AM_I) != 0x6A) return false;
  writeRegister(i, REG_CTRL3_C, 0x01);   // software reset
  delay(20);
  writeRegister(i, REG_CTRL3_C, 0x44);   // BDU + IF_INC
  writeRegister(i, REG_CTRL4_C, 0x04);   // I2C off
  writeRegister(i, REG_CTRL2_G, 0x00);   // gyro off
  writeRegister(i, REG_CTRL1_XL, CTRL1_XL_VALUE[i]);
  delay(5);
  return readRegister(i, REG_CTRL1_XL) == CTRL1_XL_VALUE[i];
}

void pollSensor(uint8_t i) {
  if (!(readRegister(i, REG_STATUS_REG) & 0x01)) return;      // no new sample yet
  uint8_t b[6];
  selectSensor(i);
  spiTransferFast(REG_OUTX_L_XL | 0x80);
  for (uint8_t k = 0; k < 6; k++) b[k] = spiTransferFast(0x00);
  deselectSensor(i);

  bool allFF = true, all00 = true;
  for (uint8_t k = 0; k < 6; k++) { if (b[k] != 0xFF) allFF = false; if (b[k] != 0x00) all00 = false; }
  if (allFF || all00) {
    if (++badReads[i] >= 5 && sensorUp[i]) { sensorUp[i] = false; Serial.printf("# %s LOST\n", ROLE[i]); }
    return;
  }
  badReads[i] = 0;
  sum[i][0] += (int16_t)((b[1] << 8) | b[0]);
  sum[i][1] += (int16_t)((b[3] << 8) | b[2]);
  sum[i][2] += (int16_t)((b[5] << 8) | b[4]);
  cnt[i]++;
}

// writes value (in 0.001 m/s^2) as text with 3 decimals, returns the new end of the buffer
char* putMilli(char* p, int32_t v) {
  if (v < 0) { *p++ = '-'; v = -v; }
  uint32_t whole = v / 1000, frac = v % 1000;
  char tmp[8]; uint8_t n = 0;
  do { tmp[n++] = '0' + whole % 10; whole /= 10; } while (whole);
  while (n) *p++ = tmp[--n];
  *p++ = '.';
  *p++ = '0' + frac / 100; *p++ = '0' + (frac / 10) % 10; *p++ = '0' + frac % 10;
  return p;
}

// 500 Hz lines (m/s^2) -> 100 Hz samples (g) -> detector. A missing back sensor simply skips the line.
void liveFeed(uint32_t tUs, bool haveBack, const float* b) {
  if (!haveBack) return;
  for (uint8_t a = 0; a < 3; a++) decSum[a] += b[a];
  if (++decN < 5) return;
  FallEvent ev;
  float gx = decSum[0] / 5.0f / 9.80665f, gy = decSum[1] / 5.0f / 9.80665f, gz = decSum[2] / 5.0f / 9.80665f;
  decSum[0] = decSum[1] = decSum[2] = 0; decN = 0;
  if (fc_push(&det, gx, gy, gz, tUs, &ev)) {
    Serial.printf("#EVT,%lu,%.2f,%.3f,%d\n", (unsigned long)ev.trig_t_us, ev.peak_g, ev.logit, ev.fall);
    if (ev.fall) { digitalWrite(LED_PIN, HIGH); ledOffAt = millis() + 2000; }
  }
}

void emitLine(uint32_t tUs) {
  char line[160]; char* p = line;
  uint32_t t = tUs; char tmp[12]; uint8_t n = 0;
  do { tmp[n++] = '0' + t % 10; t /= 10; } while (t);
  while (n) *p++ = tmp[--n];
  float back[3] = {0, 0, 0};
  bool haveBack = false;
  for (uint8_t i = 0; i < SENSOR_COUNT; i++) {
    for (uint8_t a = 0; a < 3; a++) {
      *p++ = ',';
      int32_t milli = 0;
      if (sensorUp[i] && cnt[i]) {
        milli = (int32_t)lroundf((float)sum[i][a] / cnt[i] * MMS2_PER_COUNT[i]);
        if (i == BACK_IDX) { back[a] = (float)milli * 0.001f; haveBack = true; }
      }
      p = putMilli(p, milli);
    }
    sum[i][0] = sum[i][1] = sum[i][2] = 0; cnt[i] = 0;
  }
  *p++ = '\n';
  Serial.write((uint8_t*)line, p - line);
  liveFeed(tUs, haveBack, back);
}

void startRecordingClock() {
  startUs = micros();
  nextOut = startUs + OUTPUT_PERIOD_US;
}

void setup() {
  Serial.setTxBufferSize(8192);
  Serial.begin(BAUD);
  delay(500);
  pinMode(LED_PIN, OUTPUT); digitalWrite(LED_PIN, LOW);
  pinMode(PIN_SCK, OUTPUT); pinMode(PIN_MOSI, OUTPUT); pinMode(PIN_MISO, INPUT);
  GPIO_LOW(SCK_MASK);
  for (uint8_t i = 0; i < SENSOR_COUNT; i++) { pinMode(CS_PINS[i], OUTPUT); deselectSensor(i); }
  delay(100);

  uint8_t found = 0;
  for (uint8_t i = 0; i < SENSOR_COUNT; i++) {
    sensorUp[i] = detectAndInit(i);
    if (sensorUp[i]) found++;
    Serial.printf("# %s (CS %u, %s): %s\n", ROLE[i], CS_PINS[i], RANGE_TXT[i], sensorUp[i] ? "OK" : "NOT FOUND");
  }
  Serial.printf("# %u of %u sensors, %u lines/s\n", found, SENSOR_COUNT, 1000000UL / OUTPUT_PERIOD_US);
  Serial.printf("# live detector on the back sensor: stage 1 %.1f g, stage 2 logit threshold %.3f\n", FC_THR_G, S2_THR_LOGIT);
  Serial.println("t_us,c1x,c1y,c1z,c2x,c2y,c2z,dx,dy,dz,bx,by,bz");
  fc_init(&det);
  startRecordingClock();
}

void loop() {
  if (ledOffAt && (int32_t)(millis() - ledOffAt) >= 0) { digitalWrite(LED_PIN, LOW); ledOffAt = 0; }
  for (uint8_t i = 0; i < SENSOR_COUNT; i++) if (sensorUp[i]) pollSensor(i);
  if ((int32_t)(micros() - nextOut) >= 0) {
    emitLine(nextOut - startUs);
    nextOut += OUTPUT_PERIOD_US;
    if (++lines % 5000 == 0) {                 // every ~10 s: try to bring back lost sensors
      for (uint8_t i = 0; i < SENSOR_COUNT; i++) if (!sensorUp[i] && detectAndInit(i)) {
        sensorUp[i] = true; badReads[i] = 0; Serial.printf("# %s back\n", ROLE[i]);
      }
    }
  }
}
