"""SEALS in PyTorch: the same three models as scattering.py, batched, differentiable, CUDA-ready.

In plain words: the NumPy port computes one particle at a time. Here a whole list
of particle diameters (and refractive indices) is computed in one pass on the GPU,
and PyTorch can differentiate the result, so a spectrum can be fitted.

  seals()            SEALS.m
  mie()              mie-2.m, batched over diameter and npar
  rayleigh_debye()   corrected RDG, (1 + cos^2 theta) * P(u)^2 (see scattering.py)

Everything is float64 / complex128 so it can be compared with MATLAB directly.
Refractive indices must be real, as in the default case of the lab's main.m.

Torch has no spherical Bessel functions, so they are built from recurrences:
y_n upward (stable), j_n from the ratios r_n = j_n / j_{n-1} computed downward
(stable, and it cannot overflow).
"""
import math
import torch

F64, C128 = torch.float64, torch.complex128


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _t(x, device):
    return torch.as_tensor(x, dtype=F64, device=device)


def seals(d, D, a, dcorr, P, NA, lamvec):
    """Wavelengths (float64 tensor) -> (displacement y [m], scattering angle [deg], valid mask)."""
    d, D, a, dcorr, P, NA = (_t(v, lamvec.device) for v in (d, D, a, dcorr, P, NA))
    arg = lamvec / d - torch.sin(a)
    valid = arg.abs() < 1.0
    t = torch.tan(a - torch.asin(arg.clamp(-0.9999, 0.9999)))
    y = (D / 6.0) * t / (1.0 + t * torch.tan(a))
    y = y - y[..., -1:]
    ycenter = (y[..., :1] - y[..., -1:]) / 2.0
    theta = torch.rad2deg(torch.atan((2.0 / P) * (y - ycenter + dcorr) * torch.tan(torch.asin(NA))))
    return y, theta, valid


def spherical_jy(nmax, x, extra=30):
    """j_n(x), y_n(x) for n = 0..nmax (nmax >= 1) and real x > 0 of shape (B,). Results (nmax+1, B)."""
    s, c = torch.sin(x), torch.cos(x)
    y = [-c / x, -c / x**2 - s / x]
    for n in range(1, nmax):
        y.append((2 * n + 1) / x * y[n] - y[n - 1])
    top = max(nmax, int(math.ceil(float(x.detach().max())))) + extra
    r = torch.zeros_like(x)
    ratios = [None] * (nmax + 1)
    for n in range(top, 0, -1):
        den = (2 * n + 1) / x - r
        den = torch.where(den == 0, torch.full_like(den, 1e-300), den)
        r = 1.0 / den
        if n <= nmax:
            ratios[n] = r
    j0, j1_exact = s / x, s / x**2 - c / x
    # start the product from whichever of j_0, j_1 is not close to a zero
    j1 = torch.where(j0.abs() >= j1_exact.abs(), j0 * ratios[1], j1_exact)
    j = [j0, j1]
    for n in range(2, nmax + 1):
        j.append(j[n - 1] * ratios[n])
    return torch.stack(j), torch.stack(y)


def mie_coefficients(npar, nmed, dia, lam):
    """Mie a_n, b_n for a batch; dia and npar have shape (B,). Returns (n, a_n, b_n, x), a_n is (N, B).

    Each particle keeps its own series length, as the MATLAB does; extra terms are zero.
    """
    x = math.pi * dia / (lam / nmed)
    m = npar / nmed
    own = torch.clamp(torch.round(2 + x + 4 * x.detach() ** (1 / 3)), min=5)
    nmax = int(own.max())
    n = torch.arange(1, nmax + 1, dtype=F64, device=dia.device)[:, None]
    z = m * x
    jx, yx = spherical_jy(nmax, x)
    jz, _ = spherical_jy(nmax, z)
    hx = torch.complex(jx, yx)
    jx, j1x, jz, j1z, h, h1 = jx[1:], jx[:-1], jz[1:], jz[:-1], hx[1:], hx[:-1]
    ax, az, ah = x * j1x - n * jx, z * j1z - n * jz, x * h1 - n * h
    # Beyond a small particle's own length y_n can overflow, so mask the inputs
    # of those terms too, or their gradients become NaN.
    keep = n <= own
    zero, one = torch.zeros((), dtype=C128, device=dia.device), torch.ones((), dtype=C128, device=dia.device)
    h = torch.where(keep, h, one)
    ah = torch.where(keep, ah, one)
    an = torch.where(keep, (m * m * jz * ax - jx * az) / (m * m * jz * ah - h * az), zero)
    bn = torch.where(keep, (jz * ax - jx * az) / (jz * ah - h * az), zero)
    return n[:, 0], an, bn, x


def _pi_tau(nmax, u):
    pi, tau = [torch.ones_like(u)], [u]
    if nmax > 1:
        pi.append(3 * u)
        tau.append(6 * u**2 - 3)
    for k in range(3, nmax + 1):
        pi.append(((2 * k - 1) / (k - 1)) * u * pi[-1] - (k / (k - 1)) * pi[-2])
        tau.append(k * u * pi[-1] - (k + 1) * pi[-2])
    return torch.stack(pi), torch.stack(tau)


def mie(npar, nmed, dia, lam, theta, r):
    """Exact Mie scattering for B particles at T angles (float64 tensor, radians).

    Returns a dict: sigma_s (B,), and I_p, I_s, phase_p, phase_s (B, T).
    Keeps the mie-2.m convention: I_p + I_s is TWICE the unpolarized intensity.
    """
    device = theta.device
    dia, npar = torch.broadcast_tensors(torch.atleast_1d(_t(dia, device)), torch.atleast_1d(_t(npar, device)))
    n, an, bn, x = mie_coefficients(npar, nmed, dia, lam)
    k = 2 * math.pi * nmed / lam
    pi, tau = _pi_tau(n.numel(), torch.cos(theta))
    w = ((2 * n + 1) / (n * (n + 1)))[:, None]
    wpi, wtau = (w * pi).to(C128), (w * tau).to(C128)
    S1 = an.T @ wpi + bn.T @ wtau
    S2 = an.T @ wtau + bn.T @ wpi
    phase = complex(math.cos(k * r), math.sin(k * r))
    E_par = -(phase / (-1j * k * r)) * S2
    E_perp = -(phase / (1j * k * r)) * S1
    q = 2 * ((2 * n[:, None] + 1) * (an.abs() ** 2 + bn.abs() ** 2)).sum(0) / x**2
    return dict(sigma_s=q * math.pi * (dia / 2) ** 2, I_p=E_par.abs() ** 2, I_s=E_perp.abs() ** 2,
                phase_p=E_par.angle(), phase_s=E_perp.angle())


def form_factor_P(u):
    """3 (sin u - u cos u) / u^3, with a series near 0 so that gradients stay finite."""
    small = u.abs() < 0.1
    safe = torch.where(small, torch.ones_like(u), u)
    big = 3.0 * (torch.sin(safe) - safe * torch.cos(safe)) / safe**3
    u2 = u**2
    series = 1.0 - u2 / 10.0 + u2**2 / 280.0 - u2**3 / 15120.0
    return torch.where(small, series, big)


def rayleigh_debye(dia, lam, n_bg, n_sp, theta, R):
    """Unpolarized RDG intensity, shape (B, T)."""
    device = theta.device
    dia = torch.atleast_1d(_t(dia, device))[:, None]
    n_sp = torch.atleast_1d(_t(n_sp, device))[:, None]
    a = dia / 2.0
    k = 2 * math.pi * n_bg / lam
    m = n_sp / n_bg
    u = 2 * k * a * torch.sin(theta / 2.0)
    pol = ((m**2 - 1) / (m**2 + 2)) ** 2
    return k**4 * a**6 * pol * (1 + torch.cos(theta) ** 2) * form_factor_P(u) ** 2 / (2 * R**2)
