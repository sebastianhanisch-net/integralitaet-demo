"""Suche nach einem Gegenbeispiel zu „D_A ist in jeder Instanz mit LP-Lücke echt größer als die LP“ in winzigen Instanzfamilien (Aufzählung als Wahrheit).

Die Suche läuft über erzeugte, winzige Familien (alle Daten erfunden): sie ist keine Stichprobe einer bestimmten Grundgesamtheit, und die zweite Familie wurde gezielt gewählt
(viele exakte Füllungen), nachdem die erste keinen Fund brachte. Daher gibt es keine Seltenheitsaussage, nur die Zählung je Familie.
Familie 1: n in {4, 5}, m in {2, 3}, a_ij 1..4, c_ij 1..9, b_i 3..8; Zufalls-Seeds ab 9 000 000.
Familie 2 (drei Unterfamilien): n in {5, 6}, m in {2, 3}, c_ij 1..9; (a) a_ij 2..3, b_i 4..9; (b) a_ij 1..2, b_i 2..5; (c) a_ij = 2, b_i 3..7; Zufalls-Seeds ab 9 800 000."""

import numpy as np

from ing_dual import dual_B
from ing_enum import dual_A_enum
from ing_exact import ip_bruteforce, lp_bound
from ing_rng import SplitMix64
from ing_scenario import Instance, from_arrays

FAMILY1_CONFIGS = ((4, 2), (4, 3), (5, 2), (5, 3))
FAMILY1_PER_CONFIG = 2500
FAMILY2_SUBFAMILIES = (("a in {2,3}, b in 4..9", (2, 3), (4, 9)), ("a in {1,2}, b in 2..5", (1, 2), (2, 5)), ("a gleich 2, b in 3..7", None, (3, 7)))
FAMILY2_CONFIGS = ((5, 2), (6, 2), (6, 3))
FAMILY2_PER_CONFIG = 1500


def tiny_family1(n: int, m: int, k: int):
    seed = 9_000_000 + 100_000 * n + 10_000 * m + k
    r = SplitMix64(seed)
    a = [[1 + r.below(4) for _ in range(n)] for _ in range(m)]
    c = [[1 + r.below(9) for _ in range(n)] for _ in range(m)]
    b = [3 + r.below(6) for _ in range(m)]
    return seed, from_arrays(np.array(c), np.array(a), np.array(b))


def tiny_family2(fi: int, n: int, m: int, k: int):
    _, arange, brange = FAMILY2_SUBFAMILIES[fi]
    seed = 9_800_000 + 100_000 * fi + 10_000 * n + 1_000 * m + k
    r = SplitMix64(seed)
    if arange is None:
        a = [[2 for _ in range(n)] for _ in range(m)]
    else:
        lo, hi = arange
        a = [[lo + r.below(hi - lo + 1) for _ in range(n)] for _ in range(m)]
    c = [[1 + r.below(9) for _ in range(n)] for _ in range(m)]
    b = [brange[0] + r.below(brange[1] - brange[0] + 1) for _ in range(m)]
    return seed, from_arrays(np.array(c), np.array(a), np.array(b))


def classify(inst: Instance, tol: float = 1e-7):
    """Ordnet eine winzige Instanz ein. Gibt None (IP unzulässig) oder dict(ip, lp, dA, dB, gap (IP > LP), dA_gt_lp, dA_eq_ip, ok (LP <= D_A <= IP und D_B = LP))."""
    ip = ip_bruteforce(inst)
    if ip is None:
        return None
    lp = lp_bound(inst)
    da = dual_A_enum(inst)
    db, _ = dual_B(inst)
    gap = ip - lp > tol
    return dict(ip=ip, lp=lp, dA=da, dB=db, gap=gap, dA_gt_lp=gap and da - lp > tol, dA_eq_ip=abs(da - ip) <= tol,
                ok=(lp - tol <= da <= ip + tol) and abs(db - lp) <= 1e-6)
