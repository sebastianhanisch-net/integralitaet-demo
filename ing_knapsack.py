"""Rucksack je Maschine: ganzzahliger Wert per dynamischer Programmierung und LP-Schranke nach Dantzig.

Teilproblem der Relaxation A (Zuordnung dualisiert): max sum_j v_j x_j, sum_j w_j x_j <= cap, x binär, mit Gewinn v_j = lambda_j - c_ij.
Gleichstände: Beim Zurückverfolgen wird ein Auftrag nur gewählt, wenn er den Wert ändert; bei gleichem Wert bleibt der spätere Auftrag draußen (feste Regel, plattformunabhängig)."""

import numpy as np


def knap_max(v, w, cap: int):
    """Optimaler Wert und Auswahl x (0/1-Vektor). Nur Gegenstände mit v_j > 0 kommen in Frage; w ganzzahlig, cap >= 0 ganzzahlig."""
    n = len(v)
    cap = int(cap)
    if cap < 0:
        raise ValueError("Kapazität darf nicht negativ sein")
    dp = np.zeros((n + 1, cap + 1))
    for j in range(n):
        dp[j + 1] = dp[j]
        wj = int(w[j])
        if v[j] > 0 and wj <= cap:
            dp[j + 1][wj:] = np.maximum(dp[j][wj:], dp[j][: cap + 1 - wj] + v[j])
    x = np.zeros(n, dtype=np.int64)
    cc = cap
    for j in range(n - 1, -1, -1):
        if dp[j + 1][cc] != dp[j][cc]:
            x[j] = 1
            cc -= int(w[j])
    return float(dp[n][cap]), x


def knap_lp_bound(v, w, cap: int) -> float:
    """LP-Relaxation des Rucksacks (0 <= x <= 1): nach v/w absteigend füllen, der letzte Gegenstand anteilig (Dantzig). Immer >= knap_max."""
    idx = [j for j in range(len(v)) if v[j] > 0]
    idx.sort(key=lambda j: -v[j] / w[j])
    rest = float(cap)
    tot = 0.0
    for j in idx:
        if w[j] <= rest:
            tot += v[j]
            rest -= w[j]
        else:
            tot += v[j] * rest / w[j]
            break
    return tot
