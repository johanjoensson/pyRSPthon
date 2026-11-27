"""Compare RSPt forces with finite differences of the energy."""

import numpy as np


def check_forces(engine, x, delta=0.002, v=0.0, a=()):
    """
    For each deltatau coefficient compare the gradient from the RSPt
    `forces` with a central finite difference of the energy.
    Returns a list of dicts (dof, force_gradient, fd_gradient, ratio).
    """
    x = np.asarray(x, float)
    ev = engine.evaluate(x, v, a, need_forces=True)
    if not ev.ok or ev.forces_h is None:
        raise RuntimeError(f"Reference evaluation failed ({ev.status})")
    grad = engine.basis.gradient(ev.forces_h)
    rows = []
    for h in range(x.size):
        d = np.zeros(x.size)
        d[h] = delta
        ep, em = engine.evaluate(x + d, v, a), engine.evaluate(x - d, v, a)
        if not (ep.ok and em.ok):
            raise RuntimeError(f"Finite-difference point failed for dof {h}")
        fd = (ep.energy - em.energy) / (2 * delta)
        rows.append(
            dict(
                dof=h,
                force_gradient=float(grad[h]),
                fd_gradient=float(fd),
                ratio=float(grad[h] / fd) if abs(fd) > 1e-12 else float("nan"),
            )
        )
    return rows
