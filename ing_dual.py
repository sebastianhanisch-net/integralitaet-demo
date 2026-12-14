"""Die beiden Lagrange-Relaxationen derselben Zuordnungsaufgabe und ihre exakten Dual-Werte.

A: Zuordnung dualisiert (Multiplikator lambda_j frei): Teilproblem = ein Rucksack je Maschine (ohne Ganzzahligkeitseigenschaft).
   L_A(lambda) = sum_j lambda_j - sum_i max_{x binär, a_i x <= b_i} (lambda - c_i) x.
B: Kapazität dualisiert (Multiplikator mu_i >= 0): Teilproblem = billigste Maschine je Auftrag (mit Ganzzahligkeitseigenschaft).
   L_B(mu) = sum_j min_i (c_ij + mu_i a_ij) - sum_i mu_i b_i.
Exakte Dual-Werte: D_A per Spaltengenerierung (Dantzig-Wolfe-Master, HiGHS) mit Wentges-Glättung; D_B als LP im Multiplikatorraum (LP-Dualität).
Die Spaltengenerierung meldet eine leere Hülle (kein Mengen-Mix deckt jeden Auftrag genau einmal) als solche, nie als Big-M-Wert."""

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from ing_knapsack import knap_max
from ing_scenario import Instance


def lagrange_A(inst: Instance, lam):
    """L_A(lambda) und die gewählten Mengen (eine 0/1-Zeile je Maschine)."""
    c, a, b = inst.arrays()
    lam = np.asarray(lam, dtype=float)
    tot = float(np.sum(lam))
    xs = []
    for i in range(inst.m):
        val, x = knap_max(lam - c[i], a[i], int(b[i]))
        tot -= val
        xs.append(x)
    return tot, xs


def lagrange_B(inst: Instance, mu):
    """L_B(mu) und die Zuordnung (billigste Maschine je Auftrag, bei Gleichstand die kleinste Nummer)."""
    c, a, b = inst.arrays()
    mu = np.asarray(mu, dtype=float)
    cost = c + mu[:, None] * a
    assign = np.argmin(cost, axis=0)
    return float(cost.min(axis=0).sum() - np.sum(mu * b)), assign


def dual_B(inst: Instance):
    """D_B als LP im Multiplikatorraum: max sum_j z_j - sum_i mu_i b_i, z_j <= c_ij + mu_i a_ij, mu >= 0. Gibt (D_B, mu); (inf, None), wenn die LP unzulässig ist."""
    c, a, b = inst.arrays()
    m, n = c.shape
    nv = n + m
    cost = np.zeros(nv)
    cost[:n] = -1.0
    cost[n:] = b.astype(float)
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for j in range(n):
        for i in range(m):
            rows += [r, r]
            cols += [j, n + i]
            vals += [1.0, -float(a[i][j])]
            rhs.append(float(c[i][j]))
            r += 1
    amat = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    res = linprog(cost, A_ub=amat, b_ub=np.array(rhs), bounds=[(None, None)] * n + [(0, None)] * m, method="highs-ipm")
    if res.status in (2, 3):  # duale LP unzulässig oder unbeschränkt: die Primal-LP ist unzulässig
        return float("inf"), None
    if res.status != 0:
        raise RuntimeError(f"D_B nicht gelöst: Status {res.status} ({res.message})")
    return float(-res.fun), np.array(res.x[n:])


def dual_A_cg(inst: Instance, alpha0: float = 0.7, tol: float = 1e-8, maxit: int = 3000):
    """D_A per Spaltengenerierung mit Wentges-Glättung und Start lambda_j = min_i c_ij (Wirkung von Glättung und Start einzeln nicht getrennt gemessen).

    Gibt dict(D, lam, lam_best, iters, converged, empty, ncols, best_L). `empty` = True, wenn die Hülle leer ist (D_A = +inf, D = inf, lam = None).
    Die Glättung ändert nur den Weg, nicht den Endwert (Prüfung in tests gegen Aufzählung und Multiplikatorraum)."""
    c, a, b = inst.arrays()
    m, n = c.shape
    big_m = 10.0 * float(c.max()) * n
    cols_i, cols_x, cols_cost, seen = [], [], [], set()

    def add_col(i, x):
        key = (i, x.tobytes())
        if key in seen:
            return False
        seen.add(key)
        cols_i.append(i)
        cols_x.append(x.astype(float))
        cols_cost.append(float(c[i] @ x))
        return True

    for i in range(m):
        add_col(i, np.zeros(n, dtype=np.int64))
    lam_c = c.min(axis=0).astype(float)
    best_L, xs = lagrange_A(inst, lam_c)
    for i in range(m):
        add_col(i, xs[i])
    it = 0
    converged = False
    finished = False
    master = None
    lam_m = lam_c
    art = 0.0
    while it < maxit:
        it += 1
        k = len(cols_i)
        xmat = np.array(cols_x).T
        amat = np.vstack([np.hstack([xmat, np.eye(n)]), np.zeros((m, k + n))])
        for col, i in enumerate(cols_i):
            amat[n + i, col] = 1.0
        cost = np.concatenate([np.array(cols_cost), np.full(n, big_m)])
        res = linprog(cost, A_eq=amat, b_eq=np.ones(n + m), bounds=(0, None), method="highs")
        if res.status != 0:
            raise RuntimeError(f"Master nicht gelöst: Status {res.status} ({res.message})")
        master = float(res.fun)
        art = float(np.sum(res.x[k:]))
        lam_m = np.array(res.eqlin.marginals[:n], dtype=float)
        mu = np.array(res.eqlin.marginals[n:], dtype=float)
        if master - best_L <= tol * max(1.0, abs(master)):
            converged = True
            finished = True
            break
        alpha = alpha0
        improved = False
        while True:
            lam_s = alpha * lam_c + (1 - alpha) * lam_m
            val, xs = lagrange_A(inst, lam_s)
            if val > best_L:
                best_L = val
                lam_c = lam_s.copy()
            added = 0
            for i in range(m):
                rc = float(c[i] @ xs[i]) - float(lam_m @ xs[i]) - mu[i]
                if rc < -1e-9 and add_col(i, xs[i]):
                    added += 1
            if added > 0:
                improved = True
                break
            if alpha == 0.0:
                break
            alpha = alpha / 2 if alpha >= 0.05 else 0.0
        if not improved:
            converged = master - best_L <= 1e-6 * max(1.0, abs(master))
            finished = True
            break
    # Künstliche Spalten bleiben im Optimum positiv: kein Mengen-Mix deckt jeden Auftrag genau einmal (nur, wenn die Rechnung zu Ende kam)
    empty = finished and art > 1e-7
    if empty:
        return dict(D=float("inf"), lam=None, lam_best=None, iters=it, converged=True, empty=True, ncols=len(cols_i), best_L=best_L)
    return dict(D=master, lam=lam_m, lam_best=lam_c, iters=it, converged=converged, empty=False, ncols=len(cols_i), best_L=best_L)
