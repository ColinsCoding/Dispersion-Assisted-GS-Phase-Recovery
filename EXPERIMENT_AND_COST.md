# Experiment design and cost of the intensity measurements

Status of numbers: **[sim]** reproduced from this repo's code on 2026-12-17; **[paper]** from
Solli, Gupta, Jalali, APL 95, 231108 (2009); **[calc]** arithmetic from those; **[est]** my rough
guess of a price band, *not a quote*. Get real quotes before any budget request.

## 1. What "data" means here

- **EE:** a physical quantity turned into a signal you can measure: voltage vs time from a
  photodiode, a spectrum, a waveform. It has units, noise, bandwidth, and a sample clock.
- **CE:** the same signal after the ADC: a finite array of N numbers with a bit depth and a
  sample rate, plus the bits you store and move.
- **Here:** the only data is two intensity arrays, I1(t) and I2(t), one per dispersion. The
  phase is the unknown, so it is *not* data until recovered; the sample files' "truth" is simulated.

## 2. Questions from every word of the title

| Word | Question | How to test | Data to collect |
|---|---|---|---|
| Dispersion | How much (D, ps/nm) and how well known? Does |D|·Δλ stay shorter than the pulse period? | Measure fiber delay vs wavelength with a tunable laser | Delay vs λ, spool length |
| Assisted | How different must D2 be from D1? | Sweep D2/D1 (1.05, 1.33, 3 as in paper Fig. 4) | Final mismatch vs ratio |
| Gerchberg-Saxton | Does it converge, and to the *right* answer? | Run 20+ signals, count successes **[sim]: 10/20 stall** | Success rate, mismatch per iteration |
| Phase | Can the recovered phase be checked against truth? | Use a known-phase source (e.g. a calibrated pulse shaper) | Recovered vs applied phase, rad RMS |
| Recovery | What error is acceptable (0.15 rad used here)? | Pick from the application | Error vs SNR |
| Intensity | Is the detector linear, and is the zero level known? | Vary optical power, check slope | I vs power |
| Photodetector | Bandwidth, noise, saturation? | Impulse response, dark trace | Rise time, dark RMS |
| Oscilloscope / ADC | Sampling rate ≥ 2× bandwidth, enough bits? | Compare traces at two rates | Mismatch vs rate |
| Time-domain | Are the two traces aligned in time to under one sample? | Cross-correlate the near-field traces | Delay offset |
| Noise | How many averages for SNR 30 dB? | Repeat acquisitions | RMS vs N averages |
| Kramers-Kronig | Is the sample causal (real absorption)? Slides list this as a cause of failure | Compare retrieved spectrum with a spectrometer | Spectrum overlay |

## 3. Data collected now (simulation, no hardware)

| Study | Result |
|---|---|
| 20 random signals, D=-2000/-8000, 300 it. | 10 recovered; success mismatch ≤3.9 %, stall ≥25.6 % |
| Same, D=-5000/-5750, 500 it. | 9 of 20 |
| Six sample files, mismatch at it. 1 / 500 / 2000 | 39-65 % / 2-7 % / 1-4.3 % |
| Quantum-shot sweep (7 qubits) | 0 % up to 3k shots/arm, 50 % at 30k, 100 % from 300k; error ∝ shots^-0.49 |

Lesson for the experiment: **plan on needing a trust check.** About half of random signals stall,
so the second-trace mismatch (not the recovered phase) is the pass/fail signal.

## 4. How many intensity measurements are needed

Two traces per signal (one per dispersion). Using the paper's setup **[paper]**: 36 MHz laser,
Δλ ≈ 10 nm, D1 ≈ -695 and D2 ≈ -800 ps/nm, ~40 GHz scope, 20 iterations.

- Stretched duration = |D|·Δλ = 6.95 ns and 8.0 ns **[calc]**, both under the 27.8 ns pulse period. OK.
- Trace length at a 100 GS/s scope ≈ 700 and 800 samples **[calc]**.
- Resolution ≈ scope rise time / |D| ≈ 25 ps / 695 ps/nm ≈ 0.04 nm **[calc]**.
- Averaging 1,000 pulses takes 28 µs of laser time **[calc]**. Acquisition time is negligible;
  alignment and fiber calibration are the real cost.
- Minimum dataset: 2 traces. Sensible dataset: 2 traces × 1,000 averages × ~20 repeats to measure
  the success rate: 40 averaged traces.
- Quantum version: ~480k shots per arm for 0.01 rad **[sim]**, ~960k circuit executions per signal.

## 5. Cost

| Item | Why needed | Rough band **[est]** |
|---|---|---|
| Mode-locked fiber laser, ~1550 nm, broadband | Pulse source (paper: 36 MHz) | $15k-60k new; $0 if the lab already has it |
| Dispersive fiber spools, 2 lengths | D1, D2 with ratio ≥ about 1.15-1.33 | $0.5k-3k |
| Gas cell / sample | The thing being measured | $0.3k-2k |
| Photodiode, ≥ 30-40 GHz | Intensity detector | $2k-6k |
| Real-time scope ≥ 40 GHz bandwidth | Samples the stretched pulse | $60k-200k to buy, often shared lab equipment |
| Optical isolators, splitter, attenuator, connectors | Plumbing | $1k-3k |
| Student/tech time to align and calibrate | Dominant recurring cost | weeks |

Cheapest honest route: **$0** (simulation, as above); next, use existing UCLA lab laser and
scope and buy only fibers and a cell (about $1k-5k **[est]**); buying everything new is roughly
$80k-270k **[est]**, almost all of it the scope and laser. A slower, cheaper detector chain
(a few GHz) works if the stretch is made longer (larger |D|), trading fiber loss for bandwidth.
