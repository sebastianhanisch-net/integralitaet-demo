"""Aufzählung zulässiger Maschinenmengen und zwei unabhängige Wege zu D_A für kleine Instanzen (Prüfer der Spaltengenerierung).

* `dual_A_enum`: LP über alle aufgezählten Mengen (Dantzig-Wolfe-Primalform): min sum_k c_k theta_k, jeder Auftrag genau einmal gedeckt, je Maschine Summe der Gewichte 1.
* `dual_A_lamspace`: dasselbe im Multiplikatorraum: max sum_j lambda_j + sum_i w_i, w_i + lambda(S) <= c_i(S) für alle aufgezählten Mengen S.
Beide geben None, wenn die Hülle leer ist (die Primalform ist unzulässig, der Multiplikatorraum unbeschränkt). Nur für n <= 16 gedacht (2^n Mengen je Maschine)."""

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from ing_scenario import Instance

MAX_ENUM_N = 16


def enum_sets(a_i, b_i: int, n: int):
    """Alle zulässigen Teilmengen einer Maschine als 0/1-Matrix (Zeile = Menge)."""
    if n > MAX_ENUM_N:
        raise ValueError("zu viele Aufträge für die Aufzählung")
    masks = np.zeros(1, dtype=np.int64)
    wts = np.zeros(1, dtype=np.int64)
    for j in range(n):
        wj = int(a_i[j])
        ok = wts + wj <= b_i
        masks = np.concatenate([masks, masks[ok] | (1 << j)])
        wts = np.concatenate([wts, wts[ok] + wj])
    return ((masks[:, None] >> np.arange(n)) & 1).astype(np.float64)


def dual_A_enum(inst: Instance):
    c, a, b = inst.arrays()
    m, n = c.shape
    bs, base, mach = [], [], []
    for i in range(m):
        bi = enum_sets(a[i], int(b[i]), n)
        bs.append(bi)
        base.append(bi @ c[i].astype(float))
        mach.append(np.full(len(bi), i))
    bmat = np.vstack(bs)
    base = np.concatenate(base)
    mach = np.concatenate(mach)
    k = len(base)
    aconv = sp.csr_matrix((np.ones(k), (mach, np.arange(k))), shape=(m, k))
    amat = sp.vstack([sp.csr_matrix(bmat.T), aconv]).tocsr()
    res = linprog(base, A_eq=amat, b_eq=np.ones(n + m), bounds=(0, None), method="highs-ds")
    if res.status == 2:
        return None
    if res.status != 0:
        raise RuntimeError(f"D_A (Aufzählung) nicht gelöst: Status {res.status}")
    return float(res.fun)


def dual_A_lamspace(inst: Instance):
    c, a, b = inst.arrays()
    m, n = c.shape
    rows, rhs = [], []
    for i in range(m):
        for s in enum_sets(a[i], int(b[i]), n):
            row = np.zeros(n + m)
            row[:n] = s
            row[n + i] = 1.0
            rows.append(row)
            rhs.append(float(c[i] @ s))
    res = linprog(-np.ones(n + m), A_ub=np.array(rows), b_ub=np.array(rhs), bounds=[(None, None)] * (n + m), method="highs-ipm")
    if res.status in (2, 3):
        return None
    if res.status != 0:
        raise RuntimeError(f"D_A (Multiplikatorraum) nicht gelöst: Status {res.status}")
    return float(-res.fun)
