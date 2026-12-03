#!/usr/bin/env python
"""Foreground bias in CMB-lensing x galaxy cross-correlation, and two simple mitigations.

For every simulation the *same* CMB, lensing field, galaxies and noise are analysed with and without a
non-Gaussian foreground, so the bias is a paired difference (low variance). Scenarios:

  baseline        single channel, T multipoles 100-3000
  lmax2000/1500   same, with a lower maximum temperature multipole
  deproj          two channels combined with weights that null the foreground SED (costs noise)
  deproj_sed_err  same weights, but the true foreground SED differs from the assumed one

Run:  python run_experiment.py --nsims 60
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from lensfg import (QE, Geometry, Model, amplitude_fit, calibrate_fg_amplitude, cross_spectrum,
                    estimate_total_spectrum, make_sim, observe)

L_EDGES = np.array([30, 60, 100, 150, 220, 320, 450, 650, 900.0])

ASSUMED_SED = (1.0, 0.6)  # assumed foreground scaling in channels 1, 2 (CMB scales as 1,1)
DEPROJ_W = (-ASSUMED_SED[1] / (ASSUMED_SED[0] - ASSUMED_SED[1]),
            ASSUMED_SED[0] / (ASSUMED_SED[0] - ASSUMED_SED[1]))  # weights sum to 1, w.sed = 0

SCENARIOS = {
    "baseline":       dict(label="baseline (ell_max=3000)", w=(1.0, 0.0), sed=(1.0, 0.6), lmax=3000.0),
    "lmax2000":       dict(label="ell_max=2000",            w=(1.0, 0.0), sed=(1.0, 0.6), lmax=2000.0),
    "lmax1500":       dict(label="ell_max=1500",            w=(1.0, 0.0), sed=(1.0, 0.6), lmax=1500.0),
    "deproj":         dict(label="deprojection (exact SED)", w=DEPROJ_W,  sed=(1.0, 0.6), lmax=3000.0),
    "deproj_sed_err": dict(label="deprojection (SED off by 8%)", w=DEPROJ_W, sed=(1.0, 0.65), lmax=3000.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsims", type=int, default=60)
    ap.add_argument("--ncal", type=int, default=16, help="sims used for filters and response calibration")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--side-deg", type=float, default=25.0)
    ap.add_argument("--fg-d3000", type=float, default=4.0, help="foreground D_ell at ell=3000 [uK^2]")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    t0 = time.time()
    geom = Geometry(args.n, args.side_deg)
    model = Model(geom)
    rng = np.random.default_rng(args.seed)
    fg_amp = calibrate_fg_amplitude(model, args.fg_d3000, np.random.default_rng(args.seed + 1))
    print(f"box {geom.area_deg2:.0f} deg^2, fg amplitude {fg_amp:.3f} uK rms (D_3000={args.fg_d3000} uK^2)")

    # ---- build one estimator per scenario from independent calibration sims
    cal = [make_sim(model, rng) for _ in range(args.ncal)]
    qes = {}
    for name, sc in SCENARIOS.items():
        obs = [observe(s, sc["w"], sc["sed"], fg_amp) for s in cal]
        ctot = estimate_total_spectrum(geom, obs)
        sig_only = [observe(s, sc["w"], sc["sed"], fg_amp, with_fg=False, with_noise=False) for s in cal]
        qes[name] = QE(model, ctot, 100.0, sc["lmax"]).calibrate(sig_only, [s["kappa"] for s in cal])
    print(f"calibrated {len(qes)} estimators ({time.time() - t0:.0f}s)")

    # ---- paired analysis
    nb = len(L_EDGES) - 1
    res = {n: {"clean": np.zeros((args.nsims, nb)), "fg": np.zeros((args.nsims, nb))} for n in SCENARIOS}
    truth = np.zeros((args.nsims, nb))
    recon_kk = {n: np.zeros((args.nsims, nb)) for n in SCENARIOS}
    truth_kk = np.zeros((args.nsims, nb))
    for i in range(args.nsims):
        s = make_sim(model, rng)
        ell_b, truth[i] = cross_spectrum(geom, s["kappa"], s["galaxy"], L_EDGES)
        _, truth_kk[i] = cross_spectrum(geom, s["kappa"], s["kappa"], L_EDGES)
        for name, sc in SCENARIOS.items():
            qe = qes[name]
            kc = qe.kappa_hat(observe(s, sc["w"], sc["sed"], fg_amp, with_fg=False))
            kf = qe.kappa_hat(observe(s, sc["w"], sc["sed"], fg_amp, with_fg=True))
            _, res[name]["clean"][i] = cross_spectrum(geom, kc, s["galaxy"], L_EDGES)
            _, res[name]["fg"][i] = cross_spectrum(geom, kf, s["galaxy"], L_EDGES)
            _, recon_kk[name][i] = cross_spectrum(geom, kc, s["kappa"], L_EDGES)
        if (i + 1) % 10 == 0:
            print(f"  sim {i + 1}/{args.nsims} ({time.time() - t0:.0f}s)")

    # ---- summary statistics
    template = truth.mean(0)
    survey_deg2 = 10000.0  # illustrative survey area for scaling statistical errors
    area_scale = np.sqrt(geom.area_deg2 / survey_deg2)
    summary = {"box_deg2": geom.area_deg2, "nsims": args.nsims, "fg_d3000_uK2": args.fg_d3000,
               "illustrative_survey_deg2": survey_deg2, "scenarios": {}}
    npz = {"ell": ell_b, "truth": truth, "truth_kk": truth_kk}
    for name, sc in SCENARIOS.items():
        clean, fg = res[name]["clean"], res[name]["fg"]
        sigma_l = clean.std(0, ddof=1)
        a_clean = np.array([amplitude_fit(c, template, sigma_l) for c in clean])
        a_fg = np.array([amplitude_fit(c, template, sigma_l) for c in fg])
        d = a_fg - a_clean
        sigma_a_box = a_clean.std(ddof=1)
        bias = fg.mean(0) - clean.mean(0)
        bias_err = (fg - clean).std(0, ddof=1) / np.sqrt(args.nsims)
        summary["scenarios"][name] = {
            "label": sc["label"],
            "amplitude_clean": float(a_clean.mean()),
            "amplitude_with_fg": float(a_fg.mean()),
            "amplitude_bias": float(d.mean()),
            "amplitude_bias_err": float(d.std(ddof=1) / np.sqrt(args.nsims)),
            "sigma_A_box": float(sigma_a_box),
            "sigma_A_survey": float(sigma_a_box * area_scale),
            "bias_in_sigma_box": float(d.mean() / sigma_a_box),
            "bias_in_sigma_survey": float(d.mean() / (sigma_a_box * area_scale)),
            "recon_kk_over_true": [float(x) for x in
                                   (recon_kk[name].mean(0) / truth_kk.mean(0))],
        }
        npz[f"{name}_clean"], npz[f"{name}_fg"] = clean, fg
        npz[f"{name}_bias"], npz[f"{name}_bias_err"] = bias, bias_err
    np.savez(out / "results.npz", **npz)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: {kk: v[kk] for kk in ("amplitude_clean", "amplitude_bias", "amplitude_bias_err",
                                                "sigma_A_box", "bias_in_sigma_survey")}
                      for k, v in summary["scenarios"].items()}, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
