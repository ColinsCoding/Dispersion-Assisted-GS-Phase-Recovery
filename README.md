# Dispersion-assisted phase recovery

A photodetector only measures intensity, so the phase of an optical signal is lost.
If you measure the same signal twice, after two different amounts of dispersion, the
two intensity traces together can pin down the phase. This repo recovers it with the
time-domain Gerchberg-Saxton (GS) algorithm (alternate between the two traces until the
field agrees with both), following Solli, Gupta and Jalali, *Appl. Phys. Lett.* 95,
231108 (2009). It also includes a Python port of the Jalali Lab's SEALS light-scattering
MATLAB code. Origin: UCLA ECE 279AS course project (Prof. Bahram Jalali).

![Phase recovery overview](figures/hero.png)

Every number below was re-run on 2026-12-17 (see "Verification"). Anything not re-run
is not claimed.

## Run it

```
pip install -r requirements.txt
python -m pytest tests -q
```

## What's here

| Path | What it is |
|---|---|
| `dgs/gs_core.py` | Dispersion operator and the GS iteration |
| `dgs/real_data.py` | Loads the two-trace files in `sample_data/` and runs GS on them |
| `dgs/temporal_gs.py`, `dgs/dispersive_fourier.py` | Physical-units version and the time-stretch dispersive Fourier transform |
| `dgs/phase_retrieval_ambiguities.py` | Cases where the phase can't be recovered uniquely |
| `dgs/qiskit_gs.py`, `dgs/shot_noise.py` | The same problem as a quantum circuit, and how many shots it needs |
| `seals/scattering.py` | SEALS geometry, Mie and Rayleigh-Debye scattering, ported from `seals/matlab/` |
| `scripts/` | `make_hero.py` (figure + GPU timing), `make_shot_noise.py` |

## Results (re-run and confirmed)

**How often GS works.** On 20 random smooth-phase test signals (D = -2000/-8000, normalized,
300 iterations, 30 dB SNR), GS recovered 10 to under 0.15 rad RMS phase error and stalled on
the other 10. Every success ended with arm-1 mismatch at or below 3.9 %, every stall at or
above 25.6 %, so the mismatch tells you whether an answer can be trusted without knowing the
truth. With the default pair -5000/-5750 the success rate is about the same (9 of 20 at
500 iterations), not worse. Going from D2/D1 = 1.15 to 4 made no clear difference with 20 signals.

**GS on the sample files.** Mismatch on the trace not enforced last drops from 39-65 % at the
first iteration to 2-7 % at 500 and 1-4.3 % at 2000 (QPSK slowest, 4.3 %).

**How many quantum measurements.** On the 7-qubit circuit version (D = -1000/-1150, 10 seeds
per budget), GS never recovered the phase at 3,000 shots per arm or fewer; success (under
0.1 rad RMS) was 20 % at 10k, 50 % at 30k, 80 % at 100k and 100 % from 300k. For successful
runs the error falls as shots^-0.49 (shot-noise law: -0.5): 0.022 rad at 100k, 0.0041 rad at
3M; about 480k shots per arm reach 0.01 rad. With exact probabilities the error is 4e-8 rad.
`python scripts/make_shot_noise.py` regenerates the figure (about 3 minutes on one laptop CPU).

![Shot-noise study](figures/shot_noise.png)

**SEALS port.** Against a saved MATLAB R2025b run (`tests/data/matlab_defaults.csv`): scattering
angle agrees to 5e-10 relative, geometry to 2e-11, Mie intensities to 4e-14. The CSV's MATLAB
origin cannot be re-checked without MATLAB.

**Rayleigh-Debye correction.** The MATLAB returns |P(u)(1 + cos²θ)|; the intensity should be
(1 + cos²θ)·P(u)². Against exact Mie for weakly scattering spheres, the corrected formula
follows Mie in shape to within 0.04 decades; the original is off by a factor of ~1 (300 nm),
~3 (800 nm) and ~87 (3 µm sphere).

**GPU.** `scripts/make_hero.py` on an RTX 4060: 2048 problems batched in PyTorch,
0.39 ms per signal against 16.2 ms for the NumPy loop (41x), GPU and NumPy agreeing to 3e-10.

## Things to know

- **The sample data is synthetic.** Each `.mat` file says so. Good results show the code is
  self-consistent, not that it works on lab measurements.
- The files label D as ps², but they were generated in `gs_core`'s normalized units. Their
  time vector is all zeros; `real_data.load()` rebuilds it from the sample rate.
- `gs_core.retrieve_phase` reports error against the trace it enforced last, which is ~0 after
  one iteration regardless of correctness. Use `real_data.retrieve()`, which checks the other trace.
- `gs_core.make_measurements("QPSK")` is not discrete QPSK; it is a smooth band-limited random
  phase on a constant-amplitude carrier.
- GS stalls on about half of random signals. It is not a guaranteed phase-recovery method.
- The normalized D values (-5000 etc.) are not converted to ps/nm anywhere; the paper's
  -695/-800 ps/nm cannot be mapped to them by this code.
- The paper shows ghost peaks at D2/D1 = 1.05 and clean recovery at 1.33 and 3 but states no
  threshold; the 1.33 warning in `temporal_gs.py` is this code's choice.
- `seals.scattering.mie()` keeps a quirk of the MATLAB: `I_p + I_s` is twice the unpolarized
  intensity. Halve it before comparing with Rayleigh-Debye.

## Verification

Tests: see `CHANGES.md`. All figures above were reproduced with `scripts/make_hero.py`,
`scripts/make_shot_noise.py`, and direct calls to `dgs.real_data.retrieve` and `seals.scattering`.
