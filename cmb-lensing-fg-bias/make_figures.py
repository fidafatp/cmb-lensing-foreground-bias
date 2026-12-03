#!/usr/bin/env python
"""Make the figures in ``figures/`` from ``results/`` (run ``run_experiment.py`` first)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lensfg import (QE, Geometry, Model, calibrate_fg_amplitude, estimate_total_spectrum, make_sim,
                    observe)

# validated categorical palette (light surface); text uses neutral inks, never series colours
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "lines.markersize": 8, "legend.frameon": False,
})

# scenario -> (colour, linestyle, marker, filled, short label)
STYLE = {
    "baseline":       (BLUE,   "-",  "o", True,  "baseline, $\\ell_{max}$=3000"),
    "lmax2000":       (ORANGE, "-",  "o", True,  "$\\ell_{max}$=2000"),
    "lmax1500":       (ORANGE, "--", "s", True,  "$\\ell_{max}$=1500"),
    "deproj":         (AQUA,   "-",  "D", True,  "deprojection, exact SED"),
    "deproj_sed_err": (AQUA,   "--", "D", False, "deprojection, SED 8% off"),
}
OUT = Path("figures")


def logticks(ax):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([50, 100, 200, 400, 800]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))


def load():
    summ = json.loads(Path("results/summary.json").read_text())
    npz = np.load("results/results.npz")
    return summ, npz


def fig_bias(summ, npz):
    ell, truth = npz["ell"], npz["truth"]
    template = truth.mean(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)

    # (a) fractional bias vs L
    for name in ("baseline", "lmax2000", "lmax1500", "deproj_sed_err"):
        col, ls, mk, filled, lab = STYLE[name]
        frac = npz[f"{name}_bias"] / template
        err = npz[f"{name}_bias_err"] / template
        off = {"baseline": 0.96, "lmax2000": 0.99, "lmax1500": 1.02, "deproj_sed_err": 1.05}[name]
        a.errorbar(ell * off, 100 * frac, 100 * err, color=col, ls=ls, marker=mk, ms=7,
                   mfc=col if filled else SURFACE, capsize=2, label=lab)
    a.axhline(0, color=INK2, lw=1)
    a.set_xscale("log")
    logticks(a)
    a.set_ylim(-14.5, 1.5)
    a.set_xlabel("lensing multipole $L$")
    a.set_ylabel("bias in $C_L^{\\kappa g}$  [% of truth]")
    a.set_title("Foreground bias vs scale")
    a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.8), fontsize=8.5)
    a.text(0.98, 0.04, "exact deprojection: 0 by construction", transform=a.transAxes,
           ha="right", fontsize=8, color=INK2)

    # (b) trade-off: bias in sigma vs statistical-error inflation
    s0 = summ["scenarios"]["baseline"]["sigma_A_box"]
    floor = 3e-3
    for name, sc in summ["scenarios"].items():
        col, ls, mk, filled, lab = STYLE[name]
        x = sc["sigma_A_box"] / s0
        y = abs(sc["bias_in_sigma_survey"])
        zero = y < floor
        b.plot(x, max(y, floor), mk, color=col, mfc=col if filled else SURFACE, ms=10,
               mew=2, zorder=3)
        txt = lab + ("  (≈0)" if zero else "")
        b.annotate(txt, (x, max(y, floor)), xytext=(8, 6), textcoords="offset points", fontsize=8.5,
                   color=INK)
    b.axhline(1.0, color=INK2, lw=1, ls=":")
    b.text(b.get_xlim()[0] if False else 0.99, 1.15, "bias = 1σ", fontsize=8, color=INK2)
    b.set_yscale("log")
    b.set_ylim(floor * 0.6, 40)
    b.set_xlim(0.9, 3.9)
    b.set_xlabel("statistical error on lensing amplitude  [relative to baseline]")
    b.set_ylabel("|amplitude bias|  [σ, illustrative 10 000 deg² survey]")
    b.set_title("Bias removed vs statistical power paid")
    fig.savefig(OUT / "fig_bias_tradeoff.png", dpi=200)
    plt.close(fig)


def fig_validation(summ, npz):
    ell, truth = npz["ell"], npz["truth"]
    t = truth.mean(0)
    n = truth.shape[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    # (a) absolute spectra, baseline analysis
    clean, fg = npz["baseline_clean"], npz["baseline_fg"]
    a.plot(ell, t, color=INK2, lw=2, label="truth  $C_L^{\\kappa g}$ (input maps)")
    a.errorbar(ell * 0.97, clean.mean(0), clean.std(0, ddof=1) / np.sqrt(n), color=BLUE, marker="o",
               ls="none", capsize=2, label="reconstructed, no foreground")
    a.errorbar(ell * 1.03, fg.mean(0), fg.std(0, ddof=1) / np.sqrt(n), color=ORANGE, marker="o",
               ls="none", capsize=2, label="reconstructed, with foreground")
    a.set_xscale("log")
    a.set_yscale("log")
    logticks(a)
    a.set_xlabel("lensing multipole $L$")
    a.set_ylabel("$C_L^{\\kappa g}$")
    a.set_title("Baseline analysis (mean of %d sims)" % n)
    a.legend(loc="lower left", fontsize=8.5)

    # (b) estimator validation: ratios to truth
    kk = np.array(summ["scenarios"]["baseline"]["recon_kk_over_true"])
    a2 = clean.mean(0) / t
    err = clean.std(0, ddof=1) / np.sqrt(n) / t
    b.axhline(1, color=INK2, lw=1)
    b.plot(ell, kk, "o-", color=BLUE, label="$\\langle\\hat\\kappa\\,\\kappa\\rangle / \\langle\\kappa\\kappa\\rangle$")
    b.errorbar(ell, a2, err, color=AQUA, marker="s", capsize=2,
               label="$C_L^{\\hat\\kappa g} / C_L^{\\kappa g}$ (no foreground)")
    b.set_xscale("log")
    logticks(b)
    b.set_ylim(0.8, 1.2)
    b.set_xlabel("lensing multipole $L$")
    b.set_ylabel("ratio to truth")
    b.set_title("Estimator check: unbiased without foreground")
    b.legend(loc="upper right", fontsize=8.5)
    fig.savefig(OUT / "fig_validation.png", dpi=200)
    plt.close(fig)


def fig_maps(seed=7):
    """One simulation: true and reconstructed convergence, galaxy field, foreground template."""
    geom = Geometry(512, 25.0)
    model = Model(geom)
    rng = np.random.default_rng(seed)
    amp = calibrate_fg_amplitude(model, 4.0, np.random.default_rng(seed + 1), nsims=4)
    w, sed = (1.0, 0.0), (1.0, 0.6)
    cal = [make_sim(model, rng) for _ in range(8)]
    ctot = estimate_total_spectrum(geom, [observe(s, w, sed, amp) for s in cal])
    qe = QE(model, ctot, 100.0, 3000.0).calibrate(
        [observe(s, w, sed, amp, with_fg=False, with_noise=False) for s in cal], [s["kappa"] for s in cal])
    s = make_sim(model, rng)
    khat = qe.kappa_hat(observe(s, w, sed, amp))

    lp = geom.ell < 400.0  # low-pass for display

    def smooth(m):
        return np.fft.ifft2(np.fft.fft2(m) * lp).real

    ext = [0, 25, 0, 25]
    panels = [
        ("True convergence $\\kappa$ (L<400)", smooth(s["kappa"]), "coolwarm", None),
        ("Reconstructed $\\hat\\kappa$, with foreground (L<400)", smooth(khat), "coolwarm", None),
        ("Mock galaxy density", s["galaxy"], "coolwarm", None),
        ("Foreground template (non-Gaussian)", s["fg_unit"], "Blues", None),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), constrained_layout=True)
    vk = np.abs(smooth(s["kappa"])).max()
    for ax, (title, m, cmap, _), i in zip(axs, panels, range(4)):
        if i < 2:
            im = ax.imshow(m, extent=ext, origin="lower", cmap=cmap, vmin=-vk, vmax=vk)
        elif i == 2:
            v = np.percentile(np.abs(m), 99)
            im = ax.imshow(m, extent=ext, origin="lower", cmap=cmap, vmin=-v, vmax=v)
        else:
            im = ax.imshow(m, extent=ext, origin="lower", cmap=cmap, vmin=0, vmax=np.percentile(m, 99.5))
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("deg")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(OUT / "fig_maps.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    summ, npz = load()
    fig_bias(summ, npz)
    fig_validation(summ, npz)
    fig_maps()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
