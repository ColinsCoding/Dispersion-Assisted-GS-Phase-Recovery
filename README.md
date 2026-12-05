# SEALS and dispersion-assisted phase recovery in Python

Python versions of Jalali Lab methods:

* **SEALS** (spectrally encoded angular light scattering): the lab MATLAB in `seals/matlab/`, ported to NumPy and to
  PyTorch (batched, differentiable, CUDA).
* **Time-domain Gerchberg-Saxton** phase recovery, following Solli, Gupta and Jalali, *Appl. Phys. Lett.* 95, 231108
  (2009). It started as a UCLA ECE 279AS project (Prof. Bahram Jalali, 2024) with Gabriel Morozowsky.

## Run it

```
pip install -r requirements.txt
python -m pytest tests -q
```

| Notebook | Builder | What it shows |
|---|---|---|
| `notebooks/seals_torch.ipynb` | `scripts/build_seals_torch_nb.py` | SymPy derivations, GPU Mie against MATLAB, timing, diameter fitting |
| `notebooks/results.ipynb` | `scripts/build_results_nb.py` | Phase recovery on the sample files, SEALS comparison |

## What's here

| Path | What it is |
|---|---|
| `seals/torch_scattering.py` | SEALS geometry, Mie and Rayleigh-Debye in PyTorch |
| `seals/scattering.py` | The same in NumPy/SciPy |
| `dgs/gs_core.py`, `dgs/real_data.py` | Dispersion operator, GS iteration, sample files |
| other `dgs/` modules | Variations of the iteration and its ambiguities |

## Results

![Phase recovery overview](figures/hero.png)

**How often GS works.** On 20 random smooth-phase test signals (D = -2000/-8000, normalized),
GS recovered 10 to under 0.15 rad RMS phase error and stalled on the other 10. Every success
ended with arm-1 mismatch at or below 3.9 %, every stall at or above 25.6 %. With gs_core's
default dispersion pair (-5000/-5750) it stalls much more often.

**GS on the sample files.** On all six signals the recovered field explains both traces.
Mismatch on the trace not enforced last drops from 40-65 % at the first iteration to
1-4 % after 2000 (QPSK is the slowest at 4.3 %).

**SEALS port.** Same default case through Python and the lab MATLAB (R2025b): scattering
angle agrees to 5e-10, Mie intensity, phase and cross section to about 1e-14.
`tests/test_seals_vs_matlab.py` checks this against a saved MATLAB run.

**Rayleigh-Debye correction.** The MATLAB returns |P(u)(1 + cos²θ)|. The intensity
should be (1 + cos²θ)·P(u)², the form factor squared. Compared with exact Mie theory for
weakly scattering spheres (where the approximation is supposed to hold), the squared
version matches and the original is off by up to a factor of ~100 in shape. The port
uses the corrected formula and keeps the original as `rayleigh_debye_matlab()` for
comparison.

## Things to know

- **The sample data is synthetic.** Each `.mat` file says so in its description field.
  Good results on it show the code is self-consistent, not that it works on lab
  measurements. Real measured traces would be the next step.
- The files label D as ps², but they were generated in `gs_core`'s normalized units.
  Their time vector is all zeros; `real_data.load()` rebuilds it from the sample rate.
- `gs_core.retrieve_phase` reports error against the trace it enforced last, which is
  ~0 after one iteration regardless of whether the answer is right. Use
  `real_data.retrieve()`, which checks the other trace. There is a test for this.
- `gs_core.make_measurements("QPSK")` is not discrete QPSK. It's a smooth, band-limited
  random phase (the test signal from the 2009 paper); only the name says QPSK.
- `seals.scattering.mie()` keeps a quirk of the MATLAB: `I_p + I_s` is twice the
  unpolarized intensity. Halve it before comparing with Rayleigh or RDG.

## History

A trimmed branch of a larger working repo; the full history is on `archive/full-history-2026-10-12`. Quantum-circuit
and electrodynamics side modules were removed here and remain on the `slim` branch.
