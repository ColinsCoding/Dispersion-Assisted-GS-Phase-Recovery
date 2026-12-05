"""PyTorch SEALS against the lab MATLAB run and the NumPy port, on CPU and (if present) CUDA."""
import pathlib
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scipy.special import spherical_jn, spherical_yn  # noqa: E402

from seals import scattering as S            # noqa: E402
from seals import torch_scattering as TS     # noqa: E402

M = np.loadtxt(pathlib.Path(__file__).parent / "data" / "matlab_defaults.csv", delimiter=",")
LAM, Y, TH, IP, IS, TP, TSS, IRD = M.T
p = S.DEFAULTS
LAM0 = (p["lam1"] + p["lam2"]) / 2
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def t(x, dev):
    return torch.tensor(np.asarray(x), dtype=torch.float64, device=dev)


def rel(a, b):
    return np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))


@pytest.mark.parametrize("dev", DEVICES)
def test_geometry_matches_matlab(dev):
    y, th, valid = TS.seals(p["d"], p["D"], p["a"], p["dcorr"], p["P"], p["NA"], t(LAM, dev))
    assert bool(valid.all())
    assert rel(y.cpu().numpy()[:-1], Y[:-1]) < 1e-9
    assert rel(th.cpu().numpy() + p["mangle"], TH) < 1e-9


@pytest.mark.parametrize("dev", DEVICES)
def test_mie_matches_matlab(dev):
    out = TS.mie(p["npar"], p["nmed"], p["dia"], LAM0, t(np.deg2rad(TH), dev), p["r"])
    out = {k: v[0].cpu().numpy() for k, v in out.items()}
    assert rel(out["I_p"], IP) < 1e-10 and rel(out["I_s"], IS) < 1e-10
    assert np.max(np.abs(np.angle(np.exp(1j * (out["phase_p"] - TP))))) < 1e-10
    assert np.max(np.abs(np.angle(np.exp(1j * (out["phase_s"] - TSS))))) < 1e-10


@pytest.mark.parametrize("dev", DEVICES)
def test_batch_matches_numpy_one_by_one(dev):
    dias = np.array([50e-9, 800e-9, 3e-6, 9.94e-6, 15e-6])
    npar = np.array([1.5, 1.01, 1.33, 1.39, 1.59])
    th = np.linspace(0.02, 3.1, 101)
    out = TS.mie(t(npar, dev), 1.0, t(dias, dev), LAM0, t(th, dev), 0.1)
    for i, (d, n) in enumerate(zip(dias, npar)):
        sig, ip, is_, *_ = S.mie(n, 1.0, d, LAM0, th, 0.1)
        scale = (ip + is_).max()
        assert np.max(np.abs(out["I_p"][i].cpu().numpy() - ip)) < 1e-10 * scale
        assert np.max(np.abs(out["I_s"][i].cpu().numpy() - is_)) < 1e-10 * scale
        assert abs(float(out["sigma_s"][i]) / sig - 1) < 1e-10


def test_bessel_functions_including_zeros_of_j0_and_j1():
    x = np.array([0.05, 1.0, np.pi, 2 * np.pi, 4.493409457909064, 19.7, 27.3, 80.0])
    j, y = TS.spherical_jy(40, t(x, "cpu"))
    n = np.arange(41)[:, None]
    assert np.max(np.abs(j.numpy() - spherical_jn(n, x))) < 1e-12
    ref = spherical_yn(n, x)
    ok = np.isfinite(ref)
    assert rel(y.numpy()[ok], ref[ok]) < 1e-9


@pytest.mark.parametrize("dev", DEVICES)
def test_rdg_matches_numpy(dev):
    th = np.linspace(0.0, 3.1, 200)
    got = TS.rayleigh_debye(800e-9, LAM0, 1.0, 1.01, t(th, dev), 0.1)[0].cpu().numpy()
    assert rel(got, S.rayleigh_debye(800e-9, LAM0, 1.0, 1.01, th, 0.1)) < 1e-9


def test_gradient_matches_finite_difference_even_in_a_mixed_batch():
    th = t(np.deg2rad(TH[::25]), "cpu")

    d0 = t([50e-9, p["dia"]], "cpu")           # a tiny sphere batched with a large one
    d = d0.clone().requires_grad_()
    out = TS.mie(p["npar"], 1.0, d, LAM0, th, p["r"])["I_p"]
    out[1].sum().backward()
    assert torch.isfinite(d.grad).all()
    h = 1e-12
    f = lambda v: float(TS.mie(p["npar"], 1.0, v, LAM0, th, p["r"])["I_p"].sum(dim=1)[1])
    fd = (f(d0 + t([0, h], "cpu")) - f(d0 - t([0, h], "cpu"))) / (2 * h)
    assert abs(float(d.grad[1]) / fd - 1) < 1e-5
