"""Zertifikate in Bruchrechnung (fractions) für kleine Instanzen: exakte Werte statt Gleitkomma.

* LP-Zertifikat: primale Lösung x (Zuordnung, Kapazität, 0 <= x <= 1) und duale Preise (u, mu) mit gleichem Wert.
* Hülle-Zertifikat für D_A: Konvexkombination zulässiger Maschinenmengen, die jeden Auftrag genau einmal deckt (primal), und Multiplikatoren lambda mit L_A(lambda) = Wert (dual).
Der Prüfer wirft ValueError mit einer Meldung, wenn das Zertifikat nicht stimmt; die App prüft die fest eingetragenen Zertifikate der Handbeispiele vor der Anzeige."""

import itertools
from fractions import Fraction as F

from ing_scenario import Instance

MAX_ENUM_N = 14  # 2^14 Teilmengen je Maschine bleiben aufzählbar


def feasible_sets(inst: Instance, i: int):
    """Alle zulässigen Mengen (0/1-Tupel) der Maschine i durch Aufzählung (n <= MAX_ENUM_N)."""
    if inst.n > MAX_ENUM_N:
        raise ValueError("zu viele Aufträge für die Aufzählung")
    return [x for x in itertools.product((0, 1), repeat=inst.n) if sum(inst.a[i][j] * x[j] for j in range(inst.n)) <= inst.b[i]]


def lagrange_A_exact(inst: Instance, lam) -> F:
    """L_A(lambda) in Bruchrechnung, durch Aufzählung aller zulässigen Mengen (unabhängig vom Rucksack-DP)."""
    lam = [F(v) for v in lam]
    tot = sum(lam, F(0))
    for i in range(inst.m):
        tot += min(sum(inst.c[i][j] * x[j] for j in range(inst.n)) - sum(lam[j] * x[j] for j in range(inst.n)) for x in feasible_sets(inst, i))
    return tot


def lagrange_B_exact(inst: Instance, mu) -> F:
    mu = [F(v) for v in mu]
    return sum(min(inst.c[i][j] + mu[i] * inst.a[i][j] for i in range(inst.m)) for j in range(inst.n)) - sum(mu[i] * inst.b[i] for i in range(inst.m))


def check_lp_certificate(inst: Instance, x, u, mu) -> F:
    """Prüft x (m x n) primal und (u, mu) dual; gibt den gemeinsamen Wert zurück, sonst ValueError."""
    m, n = inst.m, inst.n
    x = [[F(v) for v in row] for row in x]
    u = [F(v) for v in u]
    mu = [F(v) for v in mu]
    if not all(0 <= x[i][j] <= 1 for i in range(m) for j in range(n)):
        raise ValueError("x liegt nicht in [0, 1]")
    if not all(sum(x[i][j] for i in range(m)) == 1 for j in range(n)):
        raise ValueError("ein Auftrag ist nicht genau einmal zugeordnet")
    if not all(sum(inst.a[i][j] * x[i][j] for j in range(n)) <= inst.b[i] for i in range(m)):
        raise ValueError("eine Kapazität ist verletzt")
    if not all(v >= 0 for v in mu):
        raise ValueError("ein Kapazitätspreis ist negativ")
    if not all(u[j] <= inst.c[i][j] + mu[i] * inst.a[i][j] for i in range(m) for j in range(n)):
        raise ValueError("duale Nebenbedingung u_j <= c_ij + mu_i a_ij verletzt")
    primal = sum(inst.c[i][j] * x[i][j] for i in range(m) for j in range(n))
    dual = sum(u) - sum(mu[i] * inst.b[i] for i in range(m))
    if primal != dual:
        raise ValueError(f"primal {primal} ungleich dual {dual}")
    return primal


def check_hull_certificate(inst: Instance, theta, lam) -> F:
    """theta: Liste (Maschine 0-basiert, Menge als 0/1-Tupel, Gewicht). Prüft Zulässigkeit, je Maschine Summe 1, jeder Auftrag genau einmal gedeckt, und L_A(lambda) = Kosten."""
    m, n = inst.m, inst.n
    theta = [(i, tuple(s), F(t)) for (i, s, t) in theta]
    for (i, s, t) in theta:
        if t < 0:
            raise ValueError("negatives Gewicht")
        if sum(inst.a[i][j] * s[j] for j in range(n)) > inst.b[i]:
            raise ValueError(f"Menge {s} ist für Maschine {i + 1} nicht zulässig")
    if not all(sum(t for (i2, s, t) in theta if i2 == i) == 1 for i in range(m)):
        raise ValueError("die Gewichte einer Maschine summieren sich nicht zu 1")
    if not all(sum(t * s[j] for (i, s, t) in theta) == 1 for j in range(n)):
        raise ValueError("ein Auftrag ist nicht genau einmal gedeckt")
    primal = sum(t * sum(inst.c[i][j] * s[j] for j in range(n)) for (i, s, t) in theta)
    dual = lagrange_A_exact(inst, lam)
    if primal != dual:
        raise ValueError(f"primal {primal} ungleich dual {dual}")
    return primal


# ---------------------------------------------------------------------------------------------------------------------------------
# Fest eingetragene Zertifikate der Handbeispiele (Maschinen 0-basiert, Aufträge 0-basiert)
CERTIFICATES = {
    "H1": dict(
        lp_x=[[F(1), F(1, 10), F(1), F(3, 5)], [F(0), F(9, 10), F(0), F(2, 5)]],
        lp_u=[F(9, 2), F(8), F(2), F(19, 2)],
        lp_mu=[F(1, 2), F(3, 2)],
        hull_theta=[(0, (1, 0, 0, 1), F(1, 2)), (0, (1, 1, 1, 0), F(1, 2)), (1, (0, 0, 1, 1), F(1, 2)), (1, (0, 1, 0, 0), F(1, 2))],
        hull_lam=[F(13, 2), F(7), F(7, 2), F(21, 2)],
    ),
    "G2": dict(
        lp_x=[[F(1), F(1), F(1), F(1, 3), F(1, 3)], [F(0), F(0), F(0), F(2, 3), F(2, 3)]],
        lp_u=[F(9), F(10), F(13), F(14), F(12)],
        lp_mu=[F(5), F(4)],
        hull_theta=[(0, (1, 0, 1, 0, 1), F(1, 2)), (0, (1, 1, 1, 1, 0), F(1, 2)), (1, (0, 0, 0, 1, 0), F(1, 2)), (1, (0, 1, 0, 0, 1), F(1, 2))],
        hull_lam=[F(9), F(10), F(9), F(10), F(8)],
    ),
    "G3": dict(
        lp_x=[[F(0), F(1), F(1, 4), F(0)], [F(1), F(0), F(3, 4), F(1)]],
        lp_u=[F(2), F(5), F(7), F(2)],
        lp_mu=[F(3, 2), F(0)],
        hull_theta=[(0, (0, 1, 0, 1), F(1)), (1, (1, 0, 1, 0), F(1))],
        hull_lam=[F(2), F(2), F(7), F(1)],
    ),
    "G4": dict(
        lp_x=[[F(1), F(0), F(1), F(1)], [F(0), F(1), F(0), F(0)]],
        lp_u=[F(4), F(2), F(1), F(8)],
        lp_mu=[F(0), F(0)],
        hull_theta=[(0, (1, 0, 1, 1), F(1)), (1, (0, 1, 0, 0), F(1))],
        hull_lam=[F(4), F(2), F(1), F(8)],
    ),
}
