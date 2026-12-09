# Methods borrowed from other fields

| Field | Method | Analogy | Outcome in this project |
|---|---|---|---|
| Bearing diagnostics | envelope analysis + unbiased ACF (Autogram) | bearing impacts ↔ valve clicks | **core of the best estimator** |
| Bearing diagnostics | kurtogram (band selection) | structural resonance ↔ chest–shirt transfer band | planned |
| Gearboxes | synchronous averaging / template subtraction | gear tooth ↔ step | removes the step, does not reveal the heart |
| Speech | YIN (penalty for the shorter period) | pitch octave error ↔ HR/2 and 2·HR | **helps** (`wh`) |
| Speech | subharmonic summation (Hermes) | same | **helps** (`w2`) |
| Speech | Periodic Component Analysis (Saul & Allen) | many cochlear bands ↔ many axes | planned (later tested as πCA) |
| Radar vital signs | Harmonic MUSIC, RLS + MUSIC | breathing harmonics ↔ step harmonics | planned; implemented in simplified form as the cadence penalty |
| PPG under exercise | TROIKA, SpaMA, WFPV (candidates, motion reference, Viterbi) | accelerometer peaks ↔ step peaks | the cadence penalty helps; Viterbi does not |
| Seismology | STA/LTA, matched filter | detection of weak events | planned for beat detection at rest (matched filter later adopted) |
