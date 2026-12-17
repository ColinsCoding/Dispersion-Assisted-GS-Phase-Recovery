# What changed from the `slim` branch (b3acc0d) and why

Nothing here was pushed. This is a local trimmed copy.

## Removed (not needed for phase recovery, or claims not re-checked)
- `griffiths/` and 8 electrodynamics tests (conductor, Faraday, Maxwell, charge relaxation,
  absorption dispersion): textbook material unrelated to the measurement problem.
- `dgs/quantum_bridge.py`, `precision_phase_retrieval.py`, `gs_recursive.py`,
  `pulse_moments_group_delay.py`, `dispersion_gs_prototype.py` and their tests: side studies.
- `notebooks/` (400 KB of executed output) and `scripts/build_results_nb.py`; the figures they
  hold come from the scripts that remain.
- `figures/convergence.gif` (regenerate with `scripts/make_hero.py`).

## Claims corrected
| Where | Was | Now |
|---|---|---|
| README | default pair -5000/-5750 "stalls much more often" | 9/20 vs 10/20; no clear difference |
| README | shot-noise script "about 15 minutes" | about 3 minutes |
| README | "fitting all runs gives a slope near -1" | removed, never reproduced |
| README | Rayleigh-Debye "off by up to ~100" | 1x / 3x / 87x for 300 nm / 800 nm / 3 µm |
| README | Mie agreement "~1e-14" | 4e-14 |
| `gs_core.py` docs and warning | -695 ps/nm "translates to" D_norm ~ -5000; "|D| >= 5000 required" | no conversion exists; small |D| stagnates |
| `temporal_gs.py` | "paper recommends D2/D1 >= 1.33" | paper states no threshold; 1.33 is this code's choice |
| `dispersive_fourier.py` | "RogueGuard project" | removed, nothing in the repo supports it |

## Verified by re-running (2026-12-17)
- Test suite: 96 passed before trimming; 78 passed after (18 removed tests belong to deleted modules).
- 20-signal study, sample-file mismatch table, shot-noise table (identical), SEALS vs saved
  MATLAB CSV, Rayleigh-Debye vs Mie, GPU 41x (RTX 4060).

## Not verifiable here
- That `matlab_defaults.csv` really came from MATLAB R2025b.
- Everything about physical hardware: only simulation is in the repo.
