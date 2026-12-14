"""Subgradientenverfahren (Polyak-Schritt) für die beiden Duale; Zähleinheit: Auswertungen von L (eine Auswertung = alle Teilprobleme einmal gelöst).

Der Bezugswert des Polyak-Schritts ist der exakte Dual-Wert (D_A aus der Spaltengenerierung, D_B aus der LP): das ist nur ein Bezugspunkt zum Anzeigen des Wegs,
kein einsetzbares Verfahren (in der Praxis ist der Dual-Wert unbekannt). Schritt: t = gamma * (Bezugswert - L) / |g|^2, gamma = 1.
Startpunkt: A: lambda_j = min_i c_ij; B: mu = 0 (beide ergeben die billigste Zuordnung ohne Kapazität als erste Schranke).
Diese Fassung ist eigenständig geschrieben (nicht aus einer anderen Demo kopiert)."""

import numpy as np

from ing_dual import lagrange_A, lagrange_B
from ing_scenario import Instance


def run_A(inst: Instance, target: float, iters: int, gamma: float = 1.0):
    """Subgradient für Relaxation A. Gibt dict(L (Liste je Auswertung), best (laufendes Maximum), stop ('erreicht' | 'subgradient_null' | 'budget'), lam_best)."""
    c, a, b = inst.arrays()
    lam = c.min(axis=0).astype(float)
    return _run(lambda lam_: _eval_A(inst, lam_), lam, target, iters, gamma, project=False)


def run_B(inst: Instance, target: float, iters: int, gamma: float = 1.0):
    """Subgradient für Relaxation B (mu >= 0)."""
    mu = np.zeros(inst.m)
    return _run(lambda mu_: _eval_B(inst, mu_), mu, target, iters, gamma, project=True)


def _eval_A(inst, lam):
    val, xs = lagrange_A(inst, lam)
    g = 1.0 - np.sum(np.array(xs, dtype=float), axis=0)  # Auftrag j von keiner Maschine gewählt: g_j = 1; von zwei: g_j = -1
    return val, g


def _eval_B(inst, mu):
    c, a, b = inst.arrays()
    val, assign = lagrange_B(inst, mu)
    g = -b.astype(float)
    for j, i in enumerate(assign):
        g[i] += a[i][j]
    return val, g


def _run(evaluate, x0, target, iters, gamma, project):
    x = x0.copy()
    values, best = [], []
    best_val = -np.inf
    best_x = x.copy()
    stop = "budget"
    for _ in range(int(iters)):
        val, g = evaluate(x)
        values.append(float(val))
        if val > best_val:
            best_val = val
            best_x = x.copy()
        best.append(float(best_val))
        if val >= target - 1e-9:
            stop = "erreicht"
            break
        d = g.copy()
        if project:
            d[(x <= 0) & (g < 0)] = 0.0  # an der Grenze mu_i = 0 zählt nur die Richtung nach innen
        nrm = float(d @ d)
        if nrm <= 1e-18:
            stop = "subgradient_null"
            break
        x = x + gamma * (target - val) / nrm * d
        if project:
            x = np.maximum(x, 0.0)
    return dict(L=values, best=best, stop=stop, x_best=best_x)
