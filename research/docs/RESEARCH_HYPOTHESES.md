# Status of the research hypotheses (from RESEARCH_PLAN.md, section 4)

| H | Hypothesis | Status | Evidence |
|---|---|---|---|
| H1 | an adaptive band is better than 20–60 Hz | **partly**: 20–60 + 30–80 is better during movement; 10–30 at rest only spectrally | F3 `visibility_summary.csv`, E03, E07 |
| H2 | a better envelope (TEO, Hilbert) | open (later tested in the benchmark, A01–A04: no gain) | — |
| H3 | beat detection with a template | open (needs an SNR that is not available during movement) | — |
| H4 | motion references in the envelope (NLMS/RLS) | **rejected for this hardware**: the device sensor sees the heart as well as the chest (F3), so a reference removes the signal | F3 |
| H5 | step template | **rejected**: removes the step lines but does not reveal the heart even after 60 s averaging | proto_step_template.png, long_average_probe.csv |
| H6 | multichannel separation (πCA, CCA) | open (later tested: πCA helps at rest, A08/A27) | — |
| H7 | harmonic families instead of a penalty | **partly confirmed**: penalty at ½, 1, 2× cadence (tolerance 10%, motion gate) improves walking and marching | E05, E07 |
| H8 | octave robustness (SHS, YIN) | **confirmed**: w2 = 0.5 and wh = 0.3 | E04 |
| H9 | a better tracker | **confirmed** for motion-dependent dynamics and a 40–200 grid. Viterbi and fixed-lag smoothing do not help | E03 |
| H10 | channel fusion and selection | **confirmed**: z axes only; device useful; back not needed | E03 |
| H11 | window length | E08 | `results/tables/e08_grid_dev.csv` |
| H12 | ML ranking of candidates | **rejected** (LOSO worse than DSP, no generalisation across sessions) | E06 |
| H13 | CNN/TCN | postponed: too little data and no cardiac information during movement (later tested, E21: not adopted) | — |
| H14 | SQI and abstention | confirmed as a reporting tool (error–coverage curves) | final report |
| H15 | adaptation to the motion state from the signal | **confirmed** in a simple form (motion gate > 0.3 for σ and the penalty) | E03, E05 |
| H16 (new) | during fast movement (marching, fast walking, HR > 120) the SCG envelope through a shirt does not carry enough information | **supported**: 0–30% hits even with 60 s averaging; only 58% of windows have the correct candidate among 8 peaks. With sensors on the body (2026-12-04) fast walking reaches 1.6 BPM | F3 probe, E06, E40 |
| H17 | envelope normalisation by gait phase | **rejected** | proto_cyclo.png |
| H18 | masked ACF (quiet gait phases) | **rejected** | proto_masked.png, snr_floor.csv |
| H19 | common-mode cancellation between sensors | **rejected** | proto_cc.png, E12 |
| H20 | physiological prior from intensity | partly (needs a gate) | E10 |
| H20b | cadence-dominance gate | **confirmed** | E11 |
| H21 | self-calibration of the prior to the person | **confirmed** | E14 |
| E15 | a prior learned from the Polar generalises to a new person | **rejected** (leave-one-day-out) | E15 |
| E16 | alternative periodicity estimators (YIN, AMDF, cepstrum, LHS) | **rejected** | E16 |
| H22 | matched filter with an SCG template (generic, no Polar) | **confirmed** for rest and walking; no effect in marching | E18, E19 |
