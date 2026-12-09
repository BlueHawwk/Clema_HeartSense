# Literature review

Rule: only sources found in the search (2026-12-04) are listed. Items without a confirmed DOI or with uncertain authorship are marked **[to verify]**. Categories (spec, section 7.3):
1. HR directly from mechanical or accelerometer signals;
2. a similar biomedical problem;
3. another field;
4. a project hypothesis.

## 1. SCG and BCG: HR from body vibrations (cat. 1)

| Paper | Method | Takeaway for the project |
|---|---|---|
| Yu S., Liu S., *A Novel Adaptive Recursive Least Squares Filter to Remove the Motion Artifact in Seismocardiography*, Sensors 2020, 20(6):1596. [PMC7146394](https://pmc.ncbi.nlm.nih.gov/articles/PMC7146394) | RLS on 1 accelerometer, standing and walking, beat detection up to 98% | adaptive filtering with a motion reference (H4). Here the device and back sensors also carry the heart, so subtraction removes part of the signal (see experiments) |
| Skoric J. et al., IEEE J. Transl. Eng. Health Med. 2024 (MODWT). [DOAJ](https://doaj.org/article/5213ee41a0e64063b75f3ee49970257a) | wavelet decomposition (MODWT best) to reduce the gait artefact | candidate: wavelet band selection instead of a fixed 20–60 Hz |
| 2024 paper with simulated gait: wavelets + matrix factorisation, vertical axis, R² 0.1 → 0.8 at −15 dB. [PubMed 38606390](https://www.pubmed.gov/38606390/) **[to verify: authors]** | separation with the vertical axis as the reference | supports our finding that the z axis (dorso-ventral) is the best |
| PEP during walking, EMD on a sternal patch. [PMC5444999](https://pmc.ncbi.nlm.nih.gov/articles/PMC5444999) | EMD → better SNR and PEP | adaptive decomposition; computationally expensive on an MCU |
| Lee H., Whang M., *Heart Rate Estimated from Body Movements at Six Degrees of Freedom by CNN*, Sensors 2018, 18(5):1392. [PMC5982670](https://pmc.ncbi.nlm.nih.gov/articles/PMC5982670) | CNN on a 6-axis IMU, treadmill, ECG reference | deep learning from an accelerometer is possible but needs a lot of data from many people |
| Zia J. et al. (Inan group), *A Unified Framework for Quality Indexing and Classification of SCG Signals*, IEEE JBHI 2019. [PMC6707773](https://pmc.ncbi.nlm.nih.gov/articles/PMC6707773) | SQI by template matching (DTW) | direction for abstention and SQI |
| Centracchio J. et al., *ECG-Free Heartbeat Detection in SCG via Template Matching*, Sensors 2023, 23(10):4684. [MDPI](https://mdpi.com/1424-8220/23/10/4684) | normalised correlation with a template | beat detection (H3) |
| *ECG-Free Assessment of Cardiac Valve Events Using SCG*, arXiv 2408.09513 | bank of templates from other people | cross-person templates |
| Brüser C. et al., *Improvement of force-sensor-based HR estimation using multichannel data fusion*, IEEE JBHI 19(1), 2015 **[to verify: content]** | multichannel BCG fusion | channel fusion (H10) |
| Zhu Y. et al., IEEE EMBC 2014: cepstrum fusion of a BCG sensor array. [PDF](https://personal.ntu.edu.sg/ctguan/Publications/C_2014_Yongwei_IEEE_EMBC.pdf) | per-channel cepstrum + fusion + dynamic channel selection | the cepstrum is a periodicity estimator robust to how energy is spread over harmonics |
| BCG review, arXiv [1807.00951](https://arxiv.org/pdf/1807.00951) **[to verify: authors]** | ACF, AMDF, Bayesian fusion; ACF on a bed array MAE 1.09 BPM | ACF/AMDF as a solid baseline; Bayesian channel fusion |

## 2. PPG during exercise: the closest analogue of "weak heart rhythm + strong motion rhythm" (cat. 2)

| Paper | Method | Takeaways |
|---|---|---|
| Zhang Z., Pi Z., Liu B., *TROIKA*, IEEE TBME 2015, 62(2):522–531. [arXiv 1409.5181](https://arxiv.org/abs/1409.5181v2) | decomposition → sparse spectrum → peak tracking with verification; 2.34 BPM while running | architecture pattern: spectral candidates + tracker + verification |
| Zhang Z., *JOSS*, IEEE TBME 2015. [arXiv 1503.00688](https://arxiv.org/pdf/1503.00688) | joint sparse spectrum reconstruction of PPG and accelerometer | the motion-reference spectrum removes step peaks (our cadence penalty) |
| Salehizadeh S.M.A. et al., *SpaMA*, Sensors 2016. [PMC4732043](https://pmc.ncbi.nlm.nih.gov/articles/PMC4732043) | per-window comparison of PPG and accelerometer spectra; the motion peak can be in a neighbouring bin | **tolerance around cadence harmonics**. Here 10% is optimal, not 6% |
| Temko A., *Accurate Heart Rate Monitoring During Physical Exercises Using PPG* (WFPV), IEEE TBME 2017. [IEEE 7867772](https://ieeexplore.ieee.org/document/7867772), code on [github](https://github.com/andtem2000/PPG) | Wiener filter + phase vocoder + offline Viterbi (1.97 online / 1.37 offline BPM) | Viterbi and HMM. Here offline Viterbi did not help because the emissions are too ambiguous |
| CITRUS, arXiv [2607.18818](https://arxiv.org/pdf/2607.18818) **[to verify]** | candidate inference + temporal tracking | the same paradigm as our H12 |

## 3. Other fields (cat. 3)

| Field | Paper | Transferred idea |
|---|---|---|
| Bearing diagnostics | Antoni J., fast kurtogram (MSSP 2007) **[to verify: bibliography]**; overview: [MathWorks](https://ch.mathworks.com/help/predmaint/ug/Rolling-Element-Bearing-Fault-Diagnosis.html), Autogram (unbiased ACF) | automatic band selection before envelope analysis; **envelope + ACF = our best core** |
| Speech pitch estimation | de Cheveigné A., Kawahara H., *YIN*, JASA 2002, 111(4):1917–1930, doi:10.1121/1.1458024 | ACF with corrections against octave errors, i.e. our ac(T/2) penalty (`wh`) |
| | Hermes D., *Measurement of pitch by subharmonic summation*, JASA 1988. [TU/e](https://research.tue.nl/en/publications/measurement-of-pitch-by-subharmonic-summation/) | subharmonic summation (`w2`: +ac(2T)) |
| | Saul L., Allen J., *Periodic Component Analysis*, NIPS 2000. [NeurIPS](https://proceedings.neurips.cc/paper/2000/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html); Sameni R. et al., πCA in ECG, IEEE TBME 2008 | linear combination of channels maximising periodicity (H6) |
| Radar vital signs | *Harmonic MUSIC*, [arXiv 2408.01951](https://arxiv.org/html/2408.01951v1); DR-MUSIC (RLS + MUSIC), Sci. Rep. 2024 | explicit modelling of the interferer's harmonics (breathing for them, steps for us) |
| MRI and stimulation artefact removal (EEG/ECG), synchronous averaging (gearboxes) | general knowledge **[to verify: specific paper]** | subtraction of a step-synchronised template (H5). Removes the step lines but does not reveal the heart |

## 4. Conclusions from the literature for this project

1. The paradigm that works for PPG during exercise (TROIKA, SpaMA, WFPV): periodicity estimator → candidates → removal of motion harmonics using a reference → tracker. Our SCT-ACF is its version for the SCG envelope.
2. For impulsive signals (valve clicks) periodicity estimators (ACF, YIN, SHS, cepstrum) beat the spectral argmax. Confirmed experimentally here (E02 vs E03).
3. The SCG walking literature reports success mainly with a **sensor glued to the sternum** and an ECG reference. Our setup until 2026-12-03 (through a shirt) had much weaker contact, and during fast movement the cardiac information in the envelope practically disappeared (60 s averaging probe, `results/exploration/long_average_probe.csv`). With the sensors on the body (from 2026-12-04) fast walking works (1.6 BPM).
