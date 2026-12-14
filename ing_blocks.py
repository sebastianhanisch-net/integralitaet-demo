"""Gegenfall: eine Blockfamilie, in der die Lagrange-Lücke mit der Zahl der Blöcke verschwindet, die LP-Lücke aber nicht.

n Blöcke mit je 6 Binärvariablen, ein eigener Rucksack je Block, zwei koppelnde Grenzen, Maximierung (nach der Beschreibung in der Literatur nachgebaut, nicht der Quelltext
einer Quelle). Gewinn je Variable 5..25, Gewicht 3..12, Block-Kapazität = floor(Summe der Blockgewichte / 2); Kopplung q = 1, 2: Verbrauch 1..10 je Variable,
Grenze = floor(0,35 * Summe aller Verbräuche der Kopplung q). Alle Daten erfunden.
Wahrheit: milp (mip_rel_gap = 0, Status geprüft). Dual: LP über alle aufgezählten Blocklösungen (Dantzig-Wolfe-Form). Erwartung der Shapley-Folkman-Schranke:
im Dual-Optimum sind höchstens so viele Blöcke gebrochen wie Kopplungen (hier 2)."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from ing_rng import SplitMix64

NB = 6
NCOUP = 2


def make_blocks(n: int, seed: int):
    """Gewinne p (n x NB), Gewichte w (n x NB), Verbräuche u (NCOUP x n x NB), Blockkapazitäten cap (n), Kopplungsgrenzen bound (NCOUP); alles ganze Zahlen."""
    r = SplitMix64(seed)
    p = np.array([[5 + r.below(21) for _ in range(NB)] for _ in range(n)], dtype=np.int64)
    w = np.array([[3 + r.below(10) for _ in range(NB)] for _ in range(n)], dtype=np.int64)
    u = np.array([[[1 + r.below(10) for _ in range(NB)] for _ in range(n)] for _ in range(NCOUP)], dtype=np.int64)
    cap = np.array([int(w[b].sum()) // 2 for b in range(n)], dtype=np.int64)
    bound = np.array([(35 * int(u[q].sum())) // 100 for q in range(NCOUP)], dtype=np.int64)
    return p, w, u, cap, bound


def solve_blocks(p, w, u, cap, bound):
    """Gibt dict(opt, lp, dual, nfrac, state): ganzzahliges Optimum (milp, bewiesen), LP-Relaxation, Dual über aufgezählten Blocklösungen, Zahl gebrochener Blöcke im Dual-Optimum."""
    n = p.shape[0]
    nv = n * NB
    rows, rhs = [], []
    for b in range(n):
        row = np.zeros(nv)
        row[b * NB:(b + 1) * NB] = w[b]
        rows.append(row)
        rhs.append(cap[b])
    for q in range(NCOUP):
        rows.append(u[q].reshape(-1).astype(float))
        rhs.append(bound[q])
    amat = np.array(rows, dtype=float)
    rhs = np.array(rhs, dtype=float)
    pc = p.reshape(-1).astype(float)
    lp = linprog(-pc, A_ub=amat, b_ub=rhs, bounds=(0, 1), method="highs")
    if lp.status != 0:
        raise RuntimeError(f"Block-LP nicht gelöst: {lp.status}")
    mres = milp(-pc, constraints=[LinearConstraint(amat, -np.inf, rhs)], integrality=np.ones(nv), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})
    gap = getattr(mres, "mip_gap", 0.0)
    proven = mres.status == 0 and "ptimal" in mres.message and (gap is None or gap <= 1e-9)
    opt = float(-mres.fun) if mres.x is not None else None
    subs = ((np.arange(1 << NB)[:, None] >> np.arange(NB)) & 1).astype(float)
    colp, colu, colb = [], [], []
    for b in range(n):
        ok = (subs @ w[b].astype(float)) <= cap[b] + 1e-9
        s = subs[ok]
        colp.append(s @ p[b].astype(float))
        colu.append(np.stack([s @ u[q][b].astype(float) for q in range(NCOUP)], axis=0))
        colb.append(np.full(len(s), b))
    cp_ = np.concatenate(colp)
    cu = np.concatenate(colu, axis=1)
    cb = np.concatenate(colb)
    k = len(cp_)
    aeq = np.zeros((n, k))
    aeq[cb, np.arange(k)] = 1.0
    dres = linprog(-cp_, A_ub=cu, b_ub=bound.astype(float), A_eq=aeq, b_eq=np.ones(n), bounds=(0, None), method="highs-ds")
    if dres.status != 0:
        raise RuntimeError(f"Block-Dual nicht gelöst: {dres.status}")
    th = dres.x
    nfrac = sum(1 for b in range(n) if np.max(th[cb == b]) < 1 - 1e-7)
    return dict(opt=opt, lp=float(-lp.fun), dual=float(-dres.fun), nfrac=int(nfrac), state="optimal" if proven else "nicht bewiesen")
