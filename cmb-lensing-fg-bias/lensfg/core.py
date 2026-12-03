"""Flat-sky toolkit for studying extragalactic-foreground bias in CMB lensing x galaxy cross-correlations.

Everything is deliberately small and self-contained (numpy / scipy / CAMB):

* ``Geometry``      periodic flat-sky box and its Fourier grid
* ``theory``        CAMB lensed / unlensed TT and lensing-potential spectra
* ``Model``         spectra on the 2D grid plus all simulation settings
* ``make_sim``      lensed CMB + convergence + mock galaxies + non-Gaussian foreground + noise
* ``QE``            temperature quadratic lensing estimator (gradient form), response calibrated on sims
* ``cross_spectrum`` binned cross power of two maps

Units: temperature in micro-Kelvin, angles in radians, power spectra C_ell in uK^2 sr.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates

ARCMIN = np.pi / 180.0 / 60.0


# --------------------------------------------------------------------------- geometry
class Geometry:
    """Periodic square flat-sky patch with ``n`` x ``n`` pixels and side ``side_deg`` degrees."""

    def __init__(self, n: int = 512, side_deg: float = 25.0):
        self.n = n
        self.side = np.deg2rad(side_deg)
        self.dx = self.side / n
        self.dA = self.dx**2
        self.area = self.side**2
        k = 2.0 * np.pi * np.fft.fftfreq(n, d=self.dx)
        # axis 1 is x, axis 0 is y (numpy image convention)
        self.lx, self.ly = np.meshgrid(k, k, indexing="xy")
        self.ell = np.hypot(self.lx, self.ly)
        self.ell_min = 2.0 * np.pi / self.side
        self.ell_nyq = np.pi / self.dx

    @property
    def area_deg2(self) -> float:
        return float(np.rad2deg(self.side) ** 2)


# --------------------------------------------------------------------------- theory
@lru_cache(maxsize=2)
def theory(lmax: int = 6000) -> dict:
    """Lensed/unlensed TT and C_L^{phi phi} from CAMB (Planck-like LCDM). All as raw C_ell."""
    import camb

    pars = camb.set_params(
        H0=67.4, ombh2=0.0224, omch2=0.120, As=2.1e-9, ns=0.965, tau=0.054,
        lmax=lmax, lens_potential_accuracy=1,
    )
    res = camb.get_results(pars)
    len_cl = res.get_lensed_scalar_cls(CMB_unit="muK", raw_cl=True, lmax=lmax)
    unl_cl = res.get_unlensed_scalar_cls(CMB_unit="muK", raw_cl=True, lmax=lmax)
    pp = res.get_lens_potential_cls(lmax=lmax, raw_cl=True)
    ell = np.arange(lmax + 1, dtype=float)
    out = {
        "ell": ell,
        "tt_len": len_cl[:, 0].copy(),
        "tt_unl": unl_cl[:, 0].copy(),
        "pp": pp[:, 0].copy(),
    }
    for key in ("tt_len", "tt_unl", "pp"):
        out[key][:2] = 0.0  # no monopole / dipole
    return out


def on_grid(geom: Geometry, ell: np.ndarray, cl: np.ndarray) -> np.ndarray:
    """Interpolate an isotropic spectrum onto the 2D Fourier grid (zero outside its range)."""
    return np.interp(geom.ell, ell, cl, left=0.0, right=0.0)


# --------------------------------------------------------------------------- fields & spectra
def gaussian_field(geom: Geometry, cl2d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Real-space Gaussian random field with 2D power spectrum ``cl2d``."""
    white = rng.standard_normal((geom.n, geom.n))
    return np.fft.ifft2(np.fft.fft2(white) * np.sqrt(cl2d / geom.dA)).real


def field_variance(geom: Geometry, cl2d: np.ndarray) -> float:
    """Expected pixel variance of a Gaussian field with spectrum ``cl2d`` on this grid."""
    return float(cl2d.sum() / geom.area)


def power2d(geom: Geometry, a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Estimator of the (cross) power spectrum on the 2D grid, units of C_ell."""
    fa = np.fft.fft2(a)
    fb = fa if b is None else np.fft.fft2(b)
    return (fa * np.conj(fb)).real * geom.dA / geom.n**2


def bin_ring(geom: Geometry, p2d: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average ``p2d`` in annuli. Returns (mode-weighted mean ell, mean power) per bin."""
    idx = np.digitize(geom.ell.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1) & (geom.ell.ravel() > 0)
    cnt = np.bincount(idx[ok], minlength=len(edges) - 1).astype(float)
    cnt[cnt == 0] = np.nan
    ell_b = np.bincount(idx[ok], weights=geom.ell.ravel()[ok], minlength=len(edges) - 1) / cnt
    p_b = np.bincount(idx[ok], weights=p2d.ravel()[ok], minlength=len(edges) - 1) / cnt
    return ell_b, p_b


def cross_spectrum(geom: Geometry, a: np.ndarray, b: np.ndarray, edges: np.ndarray):
    return bin_ring(geom, power2d(geom, a, b), edges)


# --------------------------------------------------------------------------- lensing
def lens_map(geom: Geometry, unlensed: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Remap ``unlensed`` by the deflection field grad(phi): T_len(x) = T_unl(x + grad phi)."""
    phif = np.fft.fft2(phi)
    ax = np.fft.ifft2(1j * geom.lx * phif).real / geom.dx  # in pixels
    ay = np.fft.ifft2(1j * geom.ly * phif).real / geom.dx
    yy, xx = np.meshgrid(np.arange(geom.n), np.arange(geom.n), indexing="ij")
    return map_coordinates(unlensed, [yy + ay, xx + ax], order=3, mode="grid-wrap")


def convergence_from_phi(geom: Geometry, phi: np.ndarray) -> np.ndarray:
    """kappa = -1/2 laplacian(phi)  ->  kappa_ell = ell^2 phi_ell / 2."""
    return np.fft.ifft2(0.5 * geom.ell**2 * np.fft.fft2(phi)).real


# --------------------------------------------------------------------------- model & sims
@dataclass
class Model:
    """Everything needed to draw simulations. See ``make_sim``."""

    geom: Geometry
    noise_uk_arcmin: float = 6.0       # white noise level per frequency channel
    beam_fwhm_arcmin: float = 1.4
    gal_kappa_corr: float = 0.6        # galaxy field = r * kappa_hat + sqrt(1-r^2) * c_hat
    c_slope: float = 1.0               # clustering field spectrum C_ell^c ~ ell^-c_slope
    fg_lognormal_s: float = 1.5        # non-Gaussianity of the foreground (lognormal width)
    th: dict = field(default_factory=dict)

    def __post_init__(self):
        g = self.geom
        if not self.th:
            self.th = theory()
        ell = self.th["ell"]
        self.cl_len2d = on_grid(g, ell, self.th["tt_len"])
        self.cl_unl2d = on_grid(g, ell, self.th["tt_unl"])
        self.cl_pp2d = on_grid(g, ell, self.th["pp"])
        kk = 0.25 * ell**4 * self.th["pp"]
        self.cl_kk2d = on_grid(g, ell, kk)
        self.sigma_kappa = np.sqrt(field_variance(g, self.cl_kk2d))
        # clustering field
        clc = np.zeros_like(ell)
        clc[2:] = ell[2:] ** (-self.c_slope)
        self.cl_c2d = on_grid(g, ell, clc)
        self.sigma_c = np.sqrt(field_variance(g, self.cl_c2d))
        # noise, beam-deconvolved
        sig = self.beam_fwhm_arcmin * ARCMIN / np.sqrt(8.0 * np.log(2.0))
        beam = np.exp(-0.5 * g.ell**2 * sig**2)
        self.noise2d = (self.noise_uk_arcmin * ARCMIN) ** 2 / beam**2
        self.fg_norm = np.sqrt(np.exp(self.fg_lognormal_s**2) - 1.0)


def make_sim(model: Model, rng: np.random.Generator, n_channels: int = 2) -> dict:
    """Draw one realization. All components are returned separately so that analyses can be paired.

    ``galaxy`` is correlated with the true convergence (coefficient ``gal_kappa_corr``) and with the
    foreground through the shared field ``c``. ``fg_unit`` is a unit-rms, strongly non-Gaussian
    (lognormal) foreground template; amplitudes and frequency scaling are applied in ``observe``.
    """
    g = model.geom
    phi = gaussian_field(g, model.cl_pp2d, rng)
    kappa = convergence_from_phi(g, phi)
    cmb = lens_map(g, gaussian_field(g, model.cl_unl2d, rng), phi)
    c_hat = gaussian_field(g, model.cl_c2d, rng) / model.sigma_c
    r = model.gal_kappa_corr
    galaxy = r * kappa / model.sigma_kappa + np.sqrt(1.0 - r**2) * c_hat
    s = model.fg_lognormal_s
    fg_unit = (np.exp(s * c_hat - 0.5 * s**2) - 1.0) / model.fg_norm
    noise = [gaussian_field(g, model.noise2d, rng) for _ in range(n_channels)]
    return {"kappa": kappa, "cmb": cmb, "galaxy": galaxy, "fg_unit": fg_unit, "noise": noise}


def observe(sim: dict, weights, sed, fg_amp: float, with_fg: bool = True, with_noise: bool = True) -> np.ndarray:
    """Linear combination of frequency channels: sum_i w_i (cmb + sed_i * fg_amp * fg + noise_i)."""
    out = np.zeros_like(sim["cmb"])
    for w, a, n in zip(weights, sed, sim["noise"]):
        ch = sim["cmb"].copy()
        if with_fg:
            ch += a * fg_amp * sim["fg_unit"]
        if with_noise:
            ch += n
        out += w * ch
    return out


def calibrate_fg_amplitude(model: Model, d3000: float, rng: np.random.Generator, nsims: int = 6) -> float:
    """Amplitude (uK rms of ``fg_unit``) such that D_ell = ell(ell+1)C_ell/2pi equals ``d3000`` uK^2 near ell=3000."""
    g = model.geom
    edges = np.array([2500.0, 3500.0])
    vals = []
    for _ in range(nsims):
        c_hat = gaussian_field(g, model.cl_c2d, rng) / model.sigma_c
        s = model.fg_lognormal_s
        f = (np.exp(s * c_hat - 0.5 * s**2) - 1.0) / model.fg_norm
        ell_b, p_b = bin_ring(g, power2d(g, f), edges)
        vals.append(p_b[0] * ell_b[0] * (ell_b[0] + 1) / (2 * np.pi))
    return float(np.sqrt(d3000 / np.mean(vals)))


# --------------------------------------------------------------------------- quadratic estimator
def estimate_total_spectrum(geom: Geometry, maps: list[np.ndarray], width: float = 50.0) -> np.ndarray:
    """Isotropic 'measured' total power spectrum of ``maps`` on the 2D grid (used for filtering)."""
    p = np.mean([power2d(geom, m) for m in maps], axis=0)
    edges = np.arange(0.0, geom.ell_nyq * 1.5 + width, width)
    ell_b, p_b = bin_ring(geom, p, edges)
    ok = np.isfinite(p_b)
    return np.interp(geom.ell, ell_b[ok], p_b[ok])


class QE:
    """Temperature quadratic estimator in gradient form.

    d(x) = div[ X(x) grad W(x) ],  X = IFFT[T / C_tot],  W = IFFT[C_grad T / C_tot]

    This is proportional to the convergence; the proportionality (the response R_L) is calibrated on
    signal-only simulations, which is how the normalization is usually validated in practice.
    """

    def __init__(self, model: Model, ctot2d: np.ndarray, ell_min_t: float = 100.0, ell_max_t: float = 3000.0):
        self.model = model
        g = model.geom
        self.geom = g
        self.mask = (g.ell >= ell_min_t) & (g.ell <= ell_max_t)
        ctot = np.where(self.mask, ctot2d, np.inf)
        self.inv_ctot = np.where(self.mask, 1.0 / np.maximum(ctot2d, 1e-30), 0.0)
        self.wgrad = model.cl_len2d * self.inv_ctot
        self.resp_ell = None
        self.resp = None

    def raw(self, tmap: np.ndarray) -> np.ndarray:
        """Un-normalized estimator in Fourier space."""
        g = self.geom
        tf = np.fft.fft2(tmap)
        x = np.fft.ifft2(tf * self.inv_ctot).real
        wf = tf * self.wgrad
        wx = np.fft.ifft2(1j * g.lx * wf).real
        wy = np.fft.ifft2(1j * g.ly * wf).real
        return 1j * g.lx * np.fft.fft2(x * wx) + 1j * g.ly * np.fft.fft2(x * wy)

    def calibrate(self, signal_maps: list[np.ndarray], kappas: list[np.ndarray], width: float | None = None):
        """Response R(L) = <d kappa*> / <|kappa|^2> from signal-only (lensed CMB, no noise/foreground) sims."""
        g = self.geom
        width = width or 2.0 * g.ell_min
        num = np.zeros_like(g.ell)
        den = np.zeros_like(g.ell)
        for t, k in zip(signal_maps, kappas):
            kf = np.fft.fft2(k)
            num += (self.raw(t) * np.conj(kf)).real
            den += np.abs(kf) ** 2
        edges = np.arange(0.0, 2000.0 + width, width)
        _, nb = bin_ring(g, num, edges)
        ell_b, db = bin_ring(g, den, edges)
        ok = np.isfinite(nb) & np.isfinite(db) & (db > 0)
        self.resp_ell, self.resp = ell_b[ok], nb[ok] / db[ok]
        self.resp2d = np.interp(g.ell, self.resp_ell, self.resp)
        return self

    def kappa_hat(self, tmap: np.ndarray) -> np.ndarray:
        """Normalized convergence estimate (real-space map)."""
        if self.resp is None:
            raise RuntimeError("call calibrate() first")
        d = self.raw(tmap)
        with np.errstate(divide="ignore", invalid="ignore"):
            kf = np.where(self.resp2d != 0, d / self.resp2d, 0.0)
        kf[0, 0] = 0.0
        return np.fft.ifft2(kf).real


def amplitude_fit(cl_obs: np.ndarray, cl_template: np.ndarray, sigma: np.ndarray) -> float:
    """Least-squares amplitude A in cl_obs = A * cl_template with per-bin errors ``sigma``."""
    w = 1.0 / sigma**2
    return float(np.sum(w * cl_obs * cl_template) / np.sum(w * cl_template**2))
