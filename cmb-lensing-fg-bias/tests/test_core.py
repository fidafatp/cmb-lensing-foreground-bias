"""Fast sanity tests (run with ``pytest -q``). They use a small box so they finish in seconds."""
import numpy as np
import pytest

from lensfg import (QE, Geometry, Model, bin_ring, convergence_from_phi, cross_spectrum, gaussian_field,
                    make_sim, observe, power2d)
from lensfg.core import field_variance, lens_map


@pytest.fixture(scope="module")
def model():
    return Model(Geometry(256, 12.0))


def test_gaussian_field_variance_and_spectrum(model):
    g = model.geom
    rng = np.random.default_rng(0)
    f = [gaussian_field(g, model.cl_c2d, rng) for _ in range(20)]
    assert np.var(f) == pytest.approx(field_variance(g, model.cl_c2d), rel=0.1)
    edges = np.array([60.0, 120.0, 240.0])
    ell, p = bin_ring(g, np.mean([power2d(g, x) for x in f], axis=0), edges)
    _, p_th = bin_ring(g, model.cl_c2d, edges)
    np.testing.assert_allclose(p, p_th, rtol=0.15)


def test_zero_lensing_is_identity(model):
    g = model.geom
    t = gaussian_field(g, model.cl_unl2d, np.random.default_rng(1))
    np.testing.assert_allclose(lens_map(g, t, np.zeros_like(t)), t, atol=1e-8)


def test_lensing_conserves_variance_and_smooths_peaks(model):
    g = model.geom
    rng = np.random.default_rng(2)
    phi = gaussian_field(g, model.cl_pp2d, rng)
    t = gaussian_field(g, model.cl_unl2d, rng)
    tl = lens_map(g, t, phi)
    assert np.var(tl) == pytest.approx(np.var(t), rel=0.05)
    assert not np.allclose(tl, t)


def test_convergence_spectrum(model):
    g = model.geom
    rng = np.random.default_rng(3)
    ks = [convergence_from_phi(g, gaussian_field(g, model.cl_pp2d, rng)) for _ in range(20)]
    assert np.var(ks) == pytest.approx(model.sigma_kappa**2, rel=0.15)


def test_galaxy_kappa_correlation_coefficient(model):
    rng = np.random.default_rng(4)
    r = []
    for _ in range(10):
        s = make_sim(model, rng)
        r.append(np.corrcoef(s["kappa"].ravel(), s["galaxy"].ravel())[0, 1])
    # correlation is imposed per-field with coefficient 0.6 (a little less after pixel noise)
    assert 0.45 < np.mean(r) < 0.65


def test_foreground_template_is_unit_rms_and_skewed(model):
    rng = np.random.default_rng(5)
    f = np.concatenate([make_sim(model, rng)["fg_unit"].ravel() for _ in range(5)])
    assert np.std(f) == pytest.approx(1.0, rel=0.3)
    assert ((f - f.mean()) ** 3).mean() / f.std() ** 3 > 2  # strongly non-Gaussian


def test_deprojection_weights_null_foreground_and_keep_cmb():
    from run_experiment import ASSUMED_SED, DEPROJ_W

    assert sum(DEPROJ_W) == pytest.approx(1.0)  # CMB passes with unit response
    assert np.dot(DEPROJ_W, ASSUMED_SED) == pytest.approx(0.0, abs=1e-12)  # foreground removed


def test_observe_exact_deprojection_removes_foreground(model):
    from run_experiment import ASSUMED_SED, DEPROJ_W

    s = make_sim(model, np.random.default_rng(6))
    a = observe(s, DEPROJ_W, ASSUMED_SED, 3.0, with_fg=True, with_noise=False)
    b = observe(s, DEPROJ_W, ASSUMED_SED, 3.0, with_fg=False, with_noise=False)
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_qe_recovers_input_convergence_and_fg_biases_it():
    """End to end on a small box: response-calibrated QE is ~unbiased; the foreground lowers C^{kg}."""
    from lensfg import calibrate_fg_amplitude, estimate_total_spectrum

    m = Model(Geometry(256, 15.0))
    rng = np.random.default_rng(7)
    amp = calibrate_fg_amplitude(m, 4.0, rng, nsims=3)
    w, sed = (1.0, 0.0), (1.0, 0.6)
    cal = [make_sim(m, rng) for _ in range(6)]
    ctot = estimate_total_spectrum(m.geom, [observe(s, w, sed, amp) for s in cal])
    qe = QE(m, ctot, 100.0, 3000.0).calibrate(
        [observe(s, w, sed, amp, with_fg=False, with_noise=False) for s in cal], [s["kappa"] for s in cal])
    edges = np.array([80.0, 200.0, 500.0])
    ratio_clean, ratio_fg = [], []
    for _ in range(12):
        s = make_sim(m, rng)
        _, truth = cross_spectrum(m.geom, s["kappa"], s["galaxy"], edges)
        _, c = cross_spectrum(m.geom, qe.kappa_hat(observe(s, w, sed, amp, with_fg=False)), s["galaxy"], edges)
        _, f = cross_spectrum(m.geom, qe.kappa_hat(observe(s, w, sed, amp, with_fg=True)), s["galaxy"], edges)
        ratio_clean.append(c / truth)
        ratio_fg.append(f / truth)
    rc, rf = np.mean(ratio_clean, axis=0), np.mean(ratio_fg, axis=0)
    np.testing.assert_allclose(rc, 1.0, atol=0.12)
    assert np.all(rf < rc - 0.03)  # foreground gives a negative bias at every L
