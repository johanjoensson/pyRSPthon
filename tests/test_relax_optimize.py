import numpy as np
import pytest

from pyRSPthon.relax.optimize import (
    bfgs_trust,
    fd_gradient,
    line_minimum,
    quadratic_cell_search,
    quadratic_fit,
)

A = np.array([[3.0, 0.5, 0.0], [0.5, 2.0, 0.2], [0.0, 0.2, 1.0]])
X0 = np.array([0.3, -0.2, 0.1])


def f(x):
    d = x - X0
    return 0.5 * d @ A @ d + 7.0


def test_bfgs_quadratic():
    res = bfgs_trust(lambda x: (f(x), A @ (x - X0)), np.zeros(3), gtol=1e-7,
                     radius=0.1, max_radius=0.5)
    assert res.converged
    assert res.x == pytest.approx(X0, abs=1e-6)


def test_bfgs_failed_points_shrink_radius():
    calls = []

    def fg(x):
        calls.append(x.copy())
        if len(calls) == 2:
            return None
        return f(x), A @ (x - X0)

    res = bfgs_trust(fg, np.zeros(3), gtol=1e-6, radius=0.2, max_radius=0.5)
    assert res.converged


def test_bfgs_projects_translation():
    t = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    P = np.eye(3) - np.outer(t, t)
    res = bfgs_trust(lambda x: (f(x), A @ (x - X0)), np.zeros(3), gtol=1e-8,
                     radius=0.1, project=lambda v: P @ v, max_steps=100)
    # moves only in the projected subspace
    assert (res.x @ t) == pytest.approx(0.0, abs=1e-12)


def test_fd_gradient():
    e0, g = fd_gradient(f, np.zeros(3), 1e-4)
    assert g == pytest.approx(A @ (-X0), abs=1e-6)


def test_line_minimum():
    res = line_minimum(lambda x: (x - 0.37) ** 2 + 1, 0.0, 0.01, 1e-7)
    assert res.converged and res.x[0] == pytest.approx(0.37, abs=1e-5)


def test_quadratic_fit_recovers():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(20, 3))
    e = np.array([f(X0 + q) for q in d])
    c, g, H = quadratic_fit(d, e)
    assert c == pytest.approx(7.0) and H == pytest.approx(A)


def test_quadratic_cell_search_noisy():
    rng = np.random.default_rng(1)
    p0 = np.array([0.0, 0.0])
    target = np.array([0.05, -0.03])
    H = np.array([[40.0, 5.0], [5.0, 20.0]])

    def e(p):
        d = p - target
        return 0.5 * d @ H @ d + 1e-9 * rng.normal()

    res = quadratic_cell_search(e, p0, box=0.02, ptol=1e-4, etol=1e-8)
    assert res.converged
    assert res.x == pytest.approx(target, abs=2e-3)


def test_quadratic_cell_search_one_dim_failures_ignored():
    def e(p):
        return None if p[0] > 0.2 else (p[0] - 0.1) ** 2

    res = quadratic_cell_search(e, np.array([0.0]), box=0.05)
    assert res.x[0] == pytest.approx(0.1, abs=1e-3)


def test_bfgs_learns_curvature_from_rejected_steps():
    # true curvature 40, initial guess 1, generous radius: the first steps
    # overshoot and are rejected, but must still teach the Hessian.
    k = 40.0
    evals = []

    def fg(x):
        evals.append(1)
        return 0.5 * k * x @ x, k * x

    res = bfgs_trust(fg, np.array([0.01, -0.02]), gtol=1e-6, radius=0.05,
                     max_radius=0.05, curvature=1.0)
    assert res.converged and len(evals) < 15


def test_cell_search_ignores_outlier_sample():
    from pyRSPthon.relax.optimize import quadratic_cell_search

    def energy(p):
        e = 5.0 * (p[0] + 0.03) ** 2 + 3.0 * (p[1] - 0.02) ** 2
        # a spuriously low sample, as seen with RSPt on a flat surface
        if abs(p[0] - 0.0) < 1e-12 and abs(p[1] + 0.02) < 1e-12:
            e -= 0.5
        return e

    res = quadratic_cell_search(energy, [0.0, 0.0], box=0.02, ptol=1e-4, etol=1e-9, max_iter=15)
    assert res.converged
    assert abs(res.x[0] + 0.03) < 5e-3 and abs(res.x[1] - 0.02) < 5e-3


def test_bfgs_noise_floor_counts_as_converged():
    import numpy as np

    from pyRSPthon.relax.optimize import bfgs_trust

    rng = np.random.default_rng(0)

    def fg(x):
        # exact gradient slightly above gtol but energies carrying 1e-6 noise
        return 0.5 * 5.0 * np.sum((x - 0.1) ** 2) + 1e-6 * rng.standard_normal(), 5.0 * (x - 0.1)

    res = bfgs_trust(fg, np.zeros(2), gtol=1e-7, max_steps=60, radius=0.05, curvature=5.0)
    assert res.converged
    assert np.max(np.abs(res.x - 0.1)) < 1e-3


def test_cell_search_failed_point_not_rerun_and_not_false_converged():
    calls = []

    def e(p):
        calls.append(round(float(p[0]), 9))
        return None if abs(p[0] - 0.02) < 1e-9 else (p[0] - 0.05) ** 2

    res = quadratic_cell_search(e, np.array([0.0]), box=0.02, ptol=1e-4, max_iter=10)
    assert calls.count(0.02) == 1
    assert res.x[0] == pytest.approx(0.05, abs=2e-3) or not res.converged


def test_quadratic_fit_keeps_points_on_pure_noise():
    rng = np.random.default_rng(3)
    d = np.linspace(-1, 1, 5)[:, None] * 0.02
    e = 3.0 * d[:, 0] ** 2 + 1e-6 * rng.standard_normal(5)
    full = quadratic_fit(d, e, reject_outlier=False)
    assert quadratic_fit(d, e)[2] == pytest.approx(full[2])


def test_nelder_mead_with_failures_and_projection():
    from pyRSPthon.relax.optimize import nelder_mead

    t = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    P = np.eye(3) - np.outer(t, t)
    calls = []

    def e(x):
        calls.append(1)
        if np.linalg.norm(x - X0) > 5:  # never hit; failure branch below
            return None
        if len(calls) == 3:
            return None
        return f(x)

    res = nelder_mead(e, np.zeros(3), step=0.1, xtol=1e-6, ftol=1e-10,
                      max_evals=400, project=lambda m: P @ m)
    assert res.converged
    w, v = np.linalg.eigh(P)
    Q = v[:, w > 0.5]  # constrained minimum within the allowed subspace
    target = Q @ np.linalg.solve(Q.T @ A @ Q, Q.T @ A @ X0)
    assert res.x == pytest.approx(target, abs=2e-3)
    assert res.x @ t == pytest.approx(0.0, abs=1e-12)  # translation untouched
