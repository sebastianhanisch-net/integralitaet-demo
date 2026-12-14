"""Exakte Bezugswerte: LP-Relaxation, ganzzahliges Optimum (scipy.milp, HiGHS) und Aufzählung kleiner Instanzen.

„Optimum“ heißt hier: `milp` mit mip_rel_gap = 0 und Status 0; Status 1 (Limit) gilt nie als bewiesen, Status 2 ist unzulässig, alles andere „unklar“ (DEMO-PLAYBOOK §1d).
Die Aufzählung (`ip_bruteforce`) ist ein zweiter, davon unabhängiger Weg für kleine Instanzen."""

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from ing_scenario import Instance


def _compact_model(inst: Instance):
    """Kompakte Form: Variablen x_ij (Index i*n + j), Zuordnung sum_i x_ij = 1, Kapazität sum_j a_ij x_ij <= b_i."""
    c, a, b = inst.arrays()
    m, n = c.shape
    rows, cols = [], []
    for j in range(n):
        for i in range(m):
            rows.append(j)
            cols.append(i * n + j)
    a_eq = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, m * n))
    rows, cols, vals = [], [], []
    for i in range(m):
        for j in range(n):
            rows.append(i)
            cols.append(i * n + j)
            vals.append(float(a[i][j]))
    a_ub = sp.csr_matrix((vals, (rows, cols)), shape=(m, m * n))
    return c, a, b, a_eq, a_ub


def lp_solution(inst: Instance):
    """LP-Relaxation (0 <= x <= 1). Gibt dict(value, x (m x n), u (Preise der Zuordnung), mu (Preise der Kapazität)) oder None, wenn die LP unzulässig ist."""
    c, a, b, a_eq, a_ub = _compact_model(inst)
    m, n = c.shape
    res = linprog(c.reshape(-1).astype(float), A_ub=a_ub, b_ub=b.astype(float), A_eq=a_eq, b_eq=np.ones(n), bounds=(0, 1), method="highs")
    if res.status == 2:
        return None
    if res.status != 0:
        raise RuntimeError(f"LP nicht gelöst: Status {res.status} ({res.message})")
    return dict(value=float(res.fun), x=res.x.reshape(m, n), u=np.array(res.eqlin.marginals, dtype=float), mu=-np.array(res.ineqlin.marginals, dtype=float))


def lp_bound(inst: Instance):
    """Wert der LP-Relaxation oder None (unzulässig)."""
    sol = lp_solution(inst)
    return None if sol is None else sol["value"]


def ip_milp(inst: Instance, time_limit: float = 60.0):
    """Ganzzahliges Optimum per milp. Gibt (Wert oder None, Zustand): 'optimal' (bewiesen), 'unzulaessig', 'zeitlimit' (Wert = beste gefundene Lösung oder None, nicht bewiesen), 'unklar'."""
    c, a, b, a_eq, a_ub = _compact_model(inst)
    m, n = c.shape
    cons = [LinearConstraint(a_eq, np.ones(n), np.ones(n)), LinearConstraint(a_ub, -np.inf, b.astype(float))]
    res = milp(c.reshape(-1).astype(float), constraints=cons, integrality=np.ones(m * n), bounds=Bounds(0, 1),
               options={"mip_rel_gap": 0.0, "time_limit": float(time_limit), "disp": False})
    if res.status == 2:
        return None, "unzulaessig"
    if res.status == 0 and res.success and "ptimal" in res.message:
        gap = getattr(res, "mip_gap", 0.0)
        if gap is not None and gap > 1e-9:
            return float(res.fun), "unklar"
        if abs(res.fun - round(res.fun)) > 1e-6:  # die Kosten sind ganzzahlig: ein anderer Wert ist ein Löserbefund, kein Optimum
            return float(res.fun), "unklar"
        return float(round(res.fun)), "optimal"
    if res.status == 1:
        return (float(res.fun) if res.x is not None else None), "zeitlimit"
    return None, "unklar"


def ip_bruteforce(inst: Instance):
    """Aufzählung aller m^n Zuordnungen (Gegenprobe, nur kleine Instanzen, m^n <= 3 Millionen). Gibt die Kosten oder None (unzulässig)."""
    c, a, b = inst.arrays()
    m, n = c.shape
    total = m**n
    if total > 3_000_000:
        raise ValueError("zu viele Zuordnungen für die Aufzählung")
    assign = np.zeros((total, n), dtype=np.int64)
    t = np.arange(total, dtype=np.int64)
    for j in range(n):
        assign[:, j] = t % m
        t = t // m
    cost = np.zeros(total, dtype=np.int64)
    ok = np.ones(total, dtype=bool)
    for i in range(m):
        mask = assign == i
        ok &= (mask * a[i][None, :]).sum(axis=1) <= b[i]
        cost += (mask * c[i][None, :]).sum(axis=1)
    if not ok.any():
        return None
    return int(cost[ok].min())
