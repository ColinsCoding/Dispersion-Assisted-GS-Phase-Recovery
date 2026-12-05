"""Build notebooks/seals_torch.ipynb. Edit this file, rebuild, then execute the notebook."""
import pathlib
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# SEALS in SymPy and PyTorch (CUDA)

## In plain words
A broadband laser hits a particle. Gratings send each scattering angle to a different wavelength, so one spectrum is an
angular scattering pattern. The Jalali Lab's MATLAB (`seals/matlab/`) models this. Here the same model runs in PyTorch:
many particles at once on a GPU, and differentiable, so a spectrum can be fitted to recover a particle's diameter.

All spectra in the fitting section are **synthetic**.
""")
code(r"""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))
import numpy as np, sympy as sp, matplotlib.pyplot as plt, torch
from seals import scattering as S
from seals import torch_scattering as TS
sp.init_printing(use_latex="mathjax")
dev = TS.default_device()
print("torch", torch.__version__, "| device:", torch.cuda.get_device_name() if dev.type == "cuda" else "CPU (no CUDA found)")
T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=dev)
p = S.DEFAULTS; LAM0 = (p["lam1"] + p["lam2"])/2
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
""")
md(r"""
## 1. Geometry: wavelength to angle (`SEALS.m`)
$$\delta=\alpha-\arcsin\!\Big(\frac{\lambda}{d}-\sin\alpha\Big),\qquad y=\frac{D}{6}\,\frac{\tan\delta}{1+\tan\delta\tan\alpha},\qquad
\theta=\arctan\!\Big[\frac{2}{P}\,(y-y_0)\tan(\arcsin NA)\Big]$$
$y_0$ collects the offsets. SymPy gives $d\theta/d\lambda$, and PyTorch's automatic derivative must agree with it.
""")
code(r"""
lam, d, Ds, a, P, NA, y0 = sp.symbols("lambda d D alpha P NA y_0", real=True)
delta = a - sp.asin(lam/d - sp.sin(a))
y = Ds/6*sp.tan(delta)/(1 + sp.tan(delta)*sp.tan(a))
theta = sp.atan(2/P*(y - y0)*sp.tan(sp.asin(NA)))
display(sp.Eq(sp.Symbol("y"), y))
dth = sp.lambdify((lam, d, Ds, a, P, NA, y0), theta.diff(lam), "numpy")

lv = np.linspace(p["lam1"], p["lam2"], p["n_lam"])
y_np = S.seals(p["d"], p["D"], p["a"], p["dcorr"], p["P"], p["NA"], lv)[0]
dl = p["lam2"] - p["lam1"]
# y0 as the code defines it: shift by the last point, minus half the span, plus dcorr
yf = lambda l: float(y.subs({lam: l, d: p["d"], Ds: p["D"], a: p["a"]}))
y_end = yf(lv[-1]); y_off = y_end + (yf(lv[0]) - y_end)/2 - p["dcorr"]
x = T(lv).requires_grad_()
# differentiate theta(lambda) with the offsets held fixed
_, th_t, _ = TS.seals(p["d"], p["D"], p["a"], p["dcorr"], p["P"], p["NA"], x)
delta_t = p["a"] - torch.asin(x/p["d"] - np.sin(p["a"]))
y_t = p["D"]/6*torch.tan(delta_t)/(1 + torch.tan(delta_t)*np.tan(p["a"]))
th_fixed = torch.atan(2/p["P"]*(y_t - y_off)*np.tan(np.arcsin(p["NA"])))
g, = torch.autograd.grad(th_fixed.sum(), x)
sym = dth(lv, p["d"], p["D"], p["a"], p["P"], p["NA"], y_off)
print("same angle as TS.seals  :", f"{float((torch.rad2deg(th_fixed) - th_t).detach().abs().max()):.1e} deg")
print("autograd vs SymPy       :", f"{np.max(np.abs(g.cpu().numpy()/sym - 1)):.1e} relative")
assert np.max(np.abs(g.cpu().numpy()/sym - 1)) < 1e-8
""")
md(r"""
## 2. Rayleigh-Debye-Gans, and why the form factor is squared
The **field** from a weakly scattering sphere carries the factor $P(u)$, so the **intensity** carries $P(u)^2$.
`rayleighdebye.m` leaves it unsquared; the Python versions square it (tested against exact Mie theory in
`tests/test_seals_vs_matlab.py`).
""")
code(r"""
u = sp.symbols("u", positive=True)
Pu = 3*(sp.sin(u) - u*sp.cos(u))/u**3
display(sp.Eq(sp.Symbol("P(u)"), Pu), sp.Eq(sp.Symbol("series"), sp.series(Pu, u, 0, 7)))
assert sp.limit(Pu, u, 0) == 1
""")
md("## 3. Exact Mie on the GPU against the lab MATLAB run\nTorch has no spherical Bessel functions; `torch_scattering.py` builds them from recurrences.")
code(r"""
M = np.loadtxt("../tests/data/matlab_defaults.csv", delimiter=",")
LAM, Y, TH, IP, IS, TP, TSs, IRD = M.T
_, th, _ = TS.seals(p["d"], p["D"], p["a"], p["dcorr"], p["P"], p["NA"], T(LAM))
out = TS.mie(p["npar"], p["nmed"], p["dia"], LAM0, T(np.deg2rad(TH)), p["r"])
ip, is_ = out["I_p"][0].cpu().numpy(), out["I_s"][0].cpu().numpy()
errs = {"angle": np.max(np.abs((th.cpu().numpy() + p["mangle"])/TH - 1)),
        "I_p": np.max(np.abs(ip/IP - 1)), "I_s": np.max(np.abs(is_/IS - 1))}
for k, v in errs.items(): print(f"{k:6s} largest relative difference from MATLAB: {v:.1e}")
assert max(errs.values()) < 1e-9
fig, ax = plt.subplots(figsize=(8.5, 3.4))
ax.semilogy(TH, IP + IS, color=OKABE[0], lw=5, alpha=0.4, label="MATLAB")
ax.semilogy(TH, ip + is_, color=OKABE[1], ls="--", label=f"PyTorch ({dev.type})")
ax.set(xlabel="scattering angle (deg)", ylabel="I_p + I_s"); ax.legend(); plt.show()
print("Figure 1. Mie intensity against angle. The dashed PyTorch curve lies on top of the wide MATLAB curve.")
""")
md("## 4. Many particles at once: timing\n500 angles per particle, float64. NumPy loops over particles; PyTorch does one batch. Times are from this machine and this run.")
code(r"""
th_r = np.deg2rad(TH)
def timed(f):
    best = 1e9
    for _ in range(3):
        if dev.type == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter(); f()
        if dev.type == "cuda": torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best
print(" particles   NumPy loop    Torch CPU     Torch " + dev.type)
for B in (1, 100, 2000):
    dias = np.linspace(5e-6, 15e-6, B)
    t_np = timed(lambda: [S.mie(p["npar"], 1.0, q, LAM0, th_r, p["r"]) for q in dias])
    t_cpu = timed(lambda: TS.mie(p["npar"], 1.0, torch.tensor(dias), LAM0, torch.tensor(th_r), p["r"]))
    t_dev = timed(lambda: TS.mie(p["npar"], 1.0, T(dias), LAM0, T(th_r), p["r"]))
    print(f"{B:10d} {t_np*1e3:10.1f} ms {t_cpu*1e3:9.1f} ms {t_dev*1e3:9.1f} ms")
big = np.linspace(5e-6, 15e-6, 20000)
t_cpu = timed(lambda: TS.mie(p["npar"], 1.0, torch.tensor(big), LAM0, torch.tensor(th_r), p["r"]))
t_dev = timed(lambda: TS.mie(p["npar"], 1.0, T(big), LAM0, T(th_r), p["r"]))
print(f"{big.size:10d}    (skipped) {t_cpu*1e3:9.1f} ms {t_dev*1e3:9.1f} ms")
print(f"At 20000 particles {dev.type} / Torch CPU speed ratio: {t_cpu/t_dev:.1f}x")
print("Batching is the large gain over the NumPy loop. A consumer GPU is weak at float64, so read the last two columns.")
""")
md(r"""
## 5. Inverse problem: recover the diameter from a noisy spectrum
Source power is unknown, so a scale factor $s$ is fitted too. First a GPU library of 4001 diameters picks the closest
shape; then Gauss-Newton refines it, using PyTorch's forward-mode derivative with respect to diameter.
Noise is Gaussian, as a percentage of each spectrum's peak.
""")
code(r"""
import torch.autograd.forward_ad as fwd
angles = T(th_r)
def spectrum(dia):
    o = TS.mie(p["npar"], 1.0, dia, LAM0, angles, p["r"]); return o["I_p"] + o["I_s"]
def best_scale(y, m): return (y*m).sum(1, keepdim=True)/(m*m).sum(1, keepdim=True)
lib_d = T(np.linspace(5e-6, 15e-6, 4001)); lib = spectrum(lib_d)

def fit(y, steps=8):
    unit = lambda v: v/torch.linalg.vector_norm(v, dim=1, keepdim=True)
    q = lib_d[(unit(y) @ unit(lib).T).argmax(1)].clone()
    for _ in range(steps):
        with fwd.dual_level():
            m = spectrum(fwd.make_dual(q, torch.ones_like(q)))
            res = y - best_scale(y, m)*m
            r, J = fwd.unpack_dual(res)
        step = (J*r).sum(1)/(J*J).sum(1)
        q = q - step.clamp(-5e-9, 5e-9)
    return q

rng = np.random.default_rng(0)
true = T(rng.uniform(6e-6, 14e-6, 200)); clean = spectrum(true)
stats = {}
for level in (0.0, 0.01, 0.05):
    noisy = clean + level*clean.amax(1, keepdim=True)*T(rng.standard_normal(clean.shape))
    est = fit(noisy); e = (est - true).abs().cpu().numpy()*1e9
    stats[level] = e
    print(f"noise {100*level:3.0f} %:  median error {np.median(e):9.2e} nm   worst {e.max():9.2e} nm   (200 particles)")
assert stats[0.0].max() < 1e-3
""")
code(r"""
i = 0
noisy = clean[i:i+1] + 0.05*clean[i:i+1].amax()*T(np.random.default_rng(3).standard_normal((1, angles.numel())))
est = fit(noisy); m = spectrum(est); m = best_scale(noisy, m)*m
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(TH, noisy[0].cpu(), color=OKABE[0], lw=0.8, label="synthetic data, 5 % noise")
ax[0].plot(TH, m[0].cpu(), color=OKABE[1], ls="--", label="fit"); ax[0].set(xlabel="angle (deg)", ylabel="intensity"); ax[0].legend()
for (level, e), ls, col in zip(list(stats.items())[1:], ("-", "--"), OKABE[2:]):
    ax[1].plot(np.sort(e), np.linspace(0, 1, e.size), ls, color=col, label=f"{100*level:.0f} % noise")
ax[1].set(xlabel="diameter error (nm)", ylabel="fraction of particles", xscale="log"); ax[1].legend(); plt.tight_layout(); plt.show()
residual = lambda q: float(((noisy - best_scale(noisy, spectrum(q))*spectrum(q))**2).sum())
print(f"residual at the fitted diameter {residual(est):.5e}   at the true diameter {residual(true[i:i+1]):.5e}")
print(f"Figure 2. Left: one noisy spectrum (thin solid) and its fit (dashed); true {float(true[i])*1e6:.4f} um, fitted {float(est[0])*1e6:.4f} um.")
print("Right: cumulative distribution of the diameter error, 1 % noise solid, 5 % dashed.")
""")
md(r"""
**Why a fit can be far off.** In the example above, compare the two residuals: when the wrong diameter fits the noisy
data as well as or better than the true one, no optimizer can fix it. Mie ripples make distant diameters look alike.
More angles, lower noise, or a second wavelength band are the things to test next.
""")
md(r"""
## Limits
* The fit assumes the sphere's refractive index, the geometry and the noise model are exactly right. On real data they
  are not, so these errors are a floor for this model, not an instrument specification.
* Only real refractive indices (no absorption).
* `mie()` keeps the MATLAB convention $I_p+I_s=2\times$ unpolarized intensity.
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = pathlib.Path(__file__).resolve().parents[1] / "notebooks" / "seals_torch.ipynb"
nbf.write(nb, out)
print("wrote", out)
