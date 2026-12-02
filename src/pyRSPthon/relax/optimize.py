"""
Optimisers for the relaxation driver. Built on numpy/scipy; they know nothing
about RSPt: they work on callables that return None for a failed evaluation
(which is never treated as data).
"""

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


class StartFailed(RuntimeError):
    """The starting point of an optimisation could not be evaluated."""


@dataclass
class OptResult:
    x: np.ndarray
    energy: float
    converged: bool
    steps: int
    gradient: np.ndarray | None = None
    history: list = field(default_factory=list)  # (x, energy) of accepted points
    failed: bool = False  # stopped by a failed evaluation (energy is not a minimum)


def bfgs_trust(
    fun_and_grad,
    x0,
    gtol,
    max_steps=50,
    radius=0.01,
    max_radius=0.05,
    curvature=1.0,
    project=None,
    etol=0.0,
    noise_radius=1e-4,
):
    """
    BFGS with a trust radius (in the metric of x) and accept/reject on the
    actual energy change against the quadratic prediction.

    fun_and_grad(x) -> (energy, gradient) or None (failed point).
    gtol: converged when max|gradient| < gtol (after `project`).
    curvature: initial Hessian guess (isotropic), same units as g/x.
    project: optional linear projector applied to gradients and steps
             (removes rigid-translation modes).
    """
    proj = project if project is not None else (lambda v: v)
    x = np.asarray(x0, float).copy()
    res = fun_and_grad(x)
    if res is None:
        raise StartFailed("The starting point could not be evaluated")
    e, g = res[0], proj(np.asarray(res[1], float))
    n = x.size
    hess = np.eye(n) * curvature
    history = [(x.copy(), e)]
    for step in range(max_steps):
        if np.max(np.abs(g), initial=0.0) < gtol:
            return OptResult(x, e, True, step, g, history)
        while True:
            try:
                s = -np.linalg.solve(hess, g)
            except np.linalg.LinAlgError:
                s = -g / curvature
            s = proj(s)
            if g @ s >= 0:  # not a descent direction: reset to steepest descent
                hess = np.eye(n) * curvature
                s = proj(-g / curvature)
            norm = np.linalg.norm(s)
            if norm > radius:
                s *= radius / norm
            predicted = g @ s + 0.5 * s @ hess @ s
            new = fun_and_grad(x + s)
            if new is None:
                radius *= 0.25
                logger.info(f"Evaluation failed; trust radius reduced to {radius:.2e}")
                if radius < 1e-8:
                    return OptResult(x, e, False, step, g, history)
                continue
            actual = new[0] - e
            ratio = actual / predicted if predicted < 0 else -1.0
            if actual < 0 and ratio > 0.1:
                break
            if actual < 0 and abs(actual) <= etol:
                break
            # A rejected point still carries curvature information: update
            # the Hessian with it before shrinking, otherwise an initial
            # curvature that is too small keeps producing rejected steps.
            y_rej = proj(np.asarray(new[1], float)) - g
            if y_rej @ s > 1e-12 * np.linalg.norm(y_rej) * np.linalg.norm(s):
                hs = hess @ s
                hess = hess + np.outer(y_rej, y_rej) / (y_rej @ s) - np.outer(hs, hs) / (s @ hs)
            radius = min(radius, np.linalg.norm(s)) * 0.5
            logger.info(f"Step rejected (dE={actual:.2e}); radius {radius:.2e}")
            if radius < noise_radius and np.max(np.abs(g), initial=0.0) < 5 * gtol:
                # energy noise now exceeds the predicted gain: as converged
                # as the forces/energies allow
                logger.info("Converged to the noise level of the energies")
                return OptResult(x, e, True, step, g, history)
            if radius < 1e-8:
                return OptResult(x, e, False, step, g, history)
        g_new = proj(np.asarray(new[1], float))
        y = g_new - g
        if ratio > 0.75 and np.linalg.norm(s) > 0.8 * radius:
            radius = min(2 * radius, max_radius)
        x = x + s
        if y @ s > 1e-12 * np.linalg.norm(y) * np.linalg.norm(s):
            hs = hess @ s
            hess = hess + np.outer(y, y) / (y @ s) - np.outer(hs, hs) / (s @ hs)
        e, g = new[0], g_new
        history.append((x.copy(), e))
    return OptResult(x, e, bool(np.max(np.abs(g)) < gtol), max_steps, g, history)


def nelder_mead(energy, x0, step, xtol, ftol, max_evals=300, project=None):
    """
    Derivative-free minimisation with scipy's Nelder-Mead, for the
    energy-only path. Failed evaluations (None) get a large penalty so the
    simplex moves away from them; they are never data and the best *valid*
    point is returned. `project` (a symmetric projector, e.g. onto the
    space orthogonal to rigid translations) restricts the simplex to its
    range, so the zero modes are not searched. Converged when scipy reports
    that both xtol and ftol are met.
    """
    from scipy.optimize import minimize

    x0 = np.asarray(x0, float)
    e0 = energy(x0)
    if e0 is None:
        raise StartFailed("The starting point could not be evaluated")
    if project is None:
        Q = np.eye(x0.size)
    else:
        w, v = np.linalg.eigh(np.asarray(project(np.eye(x0.size)), float))
        Q = v[:, w > 0.5]  # orthonormal basis of the allowed subspace
    if Q.shape[1] == 0:
        return OptResult(x0, e0, True, 0, None, [(x0.copy(), e0)])
    valid = {tuple(x0): e0}

    def fun(z):
        x = x0 + Q @ z
        key = tuple(x)
        if key in valid:
            return valid[key]
        val = energy(x)
        if val is None:
            return e0 + 1.0
        valid[key] = val
        return val

    n = Q.shape[1]
    simplex = np.vstack([np.zeros(n), step * np.eye(n)])
    out = minimize(
        fun, np.zeros(n), method="Nelder-Mead",
        options=dict(initial_simplex=simplex, xatol=xtol, fatol=ftol,
                     maxfev=max_evals),
    )
    best = min(valid, key=valid.get)
    history = [(np.array(k), v) for k, v in valid.items()]
    return OptResult(np.array(best), valid[best], bool(out.success), int(out.nit), None, history)


def fd_gradient(energy, x, delta):
    """
    Central finite-difference gradient. energy(x) -> float or None.
    Returns (e0, g) or None if any point failed.
    """
    x = np.asarray(x, float)
    e0 = energy(x)
    if e0 is None:
        return None
    g = np.zeros(x.size)
    for i in range(x.size):
        d = np.zeros(x.size)
        d[i] = delta
        ep, em = energy(x + d), energy(x - d)
        if ep is None or em is None:
            return None
        g[i] = (ep - em) / (2 * delta)
    return e0, g


def line_minimum(energy, x0, delta, xtol, max_steps=20, max_move=0.1):
    """
    Minimise a one-dimensional energy with scipy's bounded Brent search on
    [x0-max_move, x0+max_move]. Failed evaluations (None) count as a
    large penalty and never as data; the best valid point is returned.
    delta is kept for API compatibility. Returns OptResult.
    """
    from scipy.optimize import minimize_scalar

    x0 = float(x0)
    e0 = energy(x0)
    if e0 is None:
        raise StartFailed("The starting point could not be evaluated")
    valid = {x0: e0}

    def fun(x):
        val = energy(float(x))
        if val is None:
            return e0 + 1.0
        valid[float(x)] = val
        return val

    centre, nit, success = x0, 0, False
    for _ in range(max_steps):  # re-centre while the minimum sits on the bound
        res = minimize_scalar(
            fun, bounds=(centre - max_move, centre + max_move), method="bounded",
            options=dict(xatol=xtol, maxiter=500),
        )
        nit += int(res.nit)
        success = bool(res.success)
        at_bound = abs(abs(res.x - centre) - max_move) < 10 * xtol
        if not at_bound:
            break
        centre = float(res.x)
    else:
        success = False
    xb = min(valid, key=valid.get)
    history = [(np.array([k]), v) for k, v in valid.items()]
    return OptResult(np.array([xb]), valid[xb], success, nit, None, history)


def quadratic_fit(points, energies, reject_outlier=True, outlier_abs=1e-5):
    """
    Quadratic fit; when the data are over-determined by at least two points,
    a single outlier is dropped if leaving it out reduces the residual by
    a large factor (SCF energies occasionally jump to a different state).
    """
    pts = np.asarray(points, float)
    en = np.asarray(energies, float)
    fit = _quadratic_fit(pts, en)
    if fit is None or not reject_outlier:
        return fit
    n = pts.shape[1]
    nparam = 1 + n + n * (n + 1) // 2
    if len(pts) < nparam + 2:
        return fit

    def rss(f, d, e):
        c, g, H = f
        r = c + d @ g + 0.5 * np.einsum("ki,ij,kj->k", d, H, d) - e
        return float(r @ r)

    base = rss(fit, pts, en)
    best = None
    for k in range(len(pts)):
        keep = np.arange(len(pts)) != k
        f = _quadratic_fit(pts[keep], en[keep])
        if f is None:
            continue
        r = rss(f, pts[keep], en[keep])
        if best is None or r < best[0]:
            best = (r, f)
    # relative AND absolute: pure noise (~1e-6 Ry) must not trigger a drop
    if best is not None and best[0] < 0.05 * base and (base - best[0]) > outlier_abs**2:
        return best[1]
    return fit


def _quadratic_fit(points, energies):
    """
    Least-squares fit E = c + g.d + d.H.d/2 around the first point's centre.
    points are offsets d (m, n). Returns (c, g, H) or None if underdetermined.
    """
    d = np.asarray(points, float)
    n = d.shape[1]
    iu = np.triu_indices(n)
    cols = [np.ones(len(d))] + [d[:, i] for i in range(n)]
    for i, j in zip(*iu):
        cols.append((0.5 if i == j else 1.0) * d[:, i] * d[:, j])
    A = np.stack(cols, axis=1)
    if A.shape[0] < A.shape[1]:
        return None
    coef, *_ = np.linalg.lstsq(A, np.asarray(energies, float), rcond=None)
    c, g = coef[0], coef[1 : 1 + n]
    H = np.zeros((n, n))
    for k, (i, j) in enumerate(zip(*iu)):
        H[i, j] = H[j, i] = coef[1 + n + k]
    return c, g, H


def quadratic_cell_search(
    energy,
    p0,
    box=0.02,
    ptol=1e-4,
    etol=1e-8,
    max_iter=10,
    shrink=0.5,
):
    """
    Iterated quadratic-surface search over a few cell parameters.

    Each iteration samples a design around the current point (centre, +-box
    on each axis, and the pair diagonals when there is more than one
    parameter), fits a quadratic by least squares (reusing earlier points
    within 2 boxes), and moves to the predicted minimum clipped to the box.
    Chosen over finite-difference BFGS because cell energies are noisy.
    energy(p) -> float or None. Returns OptResult; history holds every
    sampled point.
    """
    p = np.asarray(p0, float).copy()
    n = p.size
    samples = {}

    failed = set()  # failed points are never re-run and never used as data

    def sample(q):
        key = tuple(np.round(q, 12))
        if key in failed:
            return None
        if key not in samples:
            val = energy(np.asarray(q))
            if val is None:
                failed.add(key)
                return None
            samples[key] = val
        return samples[key]

    e = sample(p)
    if e is None:
        raise StartFailed("The starting point could not be evaluated")
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        design = [p]
        if n <= 2:  # full 3^n grid: over-determined fit that averages noise
            for offs in itertools.product((-1, 0, 1), repeat=n):
                if any(offs):
                    design.append(p + box * np.array(offs, float))
        else:
            for i in range(n):
                for sgn in (+1, -1):
                    q = p.copy()
                    q[i] += sgn * box
                    design.append(q)
            for i in range(n):
                for j in range(i + 1, n):
                    q = p.copy()
                    q[i] += box
                    q[j] += box
                    design.append(q)
        for q in design:
            sample(q)
        near = [
            (np.array(k), v)
            for k, v in samples.items()
            if np.max(np.abs(np.array(k) - p)) <= 2 * box + 1e-12
        ]
        fit = quadratic_fit(
            [k - p for k, _ in near], [v for _, v in near]
        )
        best_key = min(samples, key=samples.get)
        pred_gain = None
        if fit is None:
            move = np.array(best_key) - p
        else:
            _, g, H = fit
            w = np.linalg.eigvalsh(H)
            if w.min() > 1e-12:
                move = -np.linalg.solve(H, g)
            else:
                move = np.array(best_key) - p
        m = np.max(np.abs(move), initial=0.0)
        if m > box:
            move *= box / m
            m = box
        pn = p + move
        en = sample(pn)
        if fit is not None and np.linalg.eigvalsh(fit[2]).min() > 1e-12:
            # Energies are noisy (a raw lowest sample can be an outlier), so
            # follow the fitted surface instead of the raw samples.
            pred_gain = float(-(fit[1] @ move + 0.5 * move @ fit[2] @ move))
            if en is not None:
                p, e = pn, en
            gain = pred_gain
        else:
            gain = e - en if en is not None else 0.0
            if en is not None and en < e:
                p, e = pn, en
            elif samples[best_key] < e:
                p, e = np.array(best_key), samples[best_key]
        # without a usable (positive definite) fit the step is only a guess:
        # a zero move then means "no information", not "converged"
        if pred_gain is not None and (m < ptol or gain < etol):
            converged = True
            break
        if m < 0.5 * box:
            box = max(box * shrink, ptol)
    hist = [(np.array(k), v) for k, v in samples.items()]
    return OptResult(p, e, converged, it, None, hist)
