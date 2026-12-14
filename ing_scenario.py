"""Szenario: Instanzen der verallgemeinerten Zuordnung (GAP, Minimierung): n Aufträge (Fahrten) auf m Maschinen (Fahrzeuge).

Kosten c_ij (Euro-Einheiten), Verbrauch a_ij (Stunden), Kapazität b_i (Stunden); jeder Auftrag genau einmal, je Maschine Summe der Verbräuche höchstens b_i.
Alle Daten sind erfunden. Die Familie ist die einheitliche der Linie (aus dem Gedächtnis nachgebaut, nicht an OR-Library-Dateien geprüft):
* Typ C: a_ij gleichverteilt auf 5..25, c_ij unabhängig gleichverteilt auf 10..50.
* Typ D: a_ij gleichverteilt auf 1..100, c_ij = 111 - a_ij + u mit u gleichverteilt auf -10..10 (Kosten und Verbrauch gegenläufig).
* Kapazität b_i = floor(kappa * sum_j a_ij / m), kappa = „Kapazität in % der mittleren Last“ (größer = lockerer); gerechnet in ganzen Zahlen.
"""

from dataclasses import dataclass

import numpy as np

from ing_rng import SplitMix64


@dataclass(frozen=True)
class Instance:
    """c, a: m Zeilen (Maschinen) mal n Spalten (Aufträge), b: m Kapazitäten; alles ganze Zahlen."""

    c: tuple
    a: tuple
    b: tuple

    @property
    def m(self) -> int:
        return len(self.c)

    @property
    def n(self) -> int:
        return len(self.c[0])

    def arrays(self):
        return np.array(self.c, dtype=np.int64), np.array(self.a, dtype=np.int64), np.array(self.b, dtype=np.int64)


def from_arrays(c, a, b) -> Instance:
    return Instance(tuple(tuple(int(v) for v in row) for row in c), tuple(tuple(int(v) for v in row) for row in a), tuple(int(v) for v in b))


def capacity(a_row_sum: int, m: int, kappa_pct: int) -> int:
    """b_i = floor(kappa * sum_j a_ij / m) mit kappa = kappa_pct / 100, in ganzen Zahlen gerechnet (plattformfest)."""
    return (kappa_pct * a_row_sum) // (100 * m)


def make_instance(typ: str, kappa_pct: int, n: int, m: int, seed: int) -> Instance:
    """Deterministisch aus (typ, kappa_pct, n, m, seed): erst alle Verbräuche (Maschine für Maschine), dann alle Kosten."""
    if typ not in ("C", "D"):
        raise ValueError(f"unbekannter Typ {typ!r}")
    if n < 1 or m < 1:
        raise ValueError("n und m müssen mindestens 1 sein")
    r = SplitMix64(seed)
    if typ == "C":
        a = [[5 + r.below(21) for _ in range(n)] for _ in range(m)]
        c = [[10 + r.below(41) for _ in range(n)] for _ in range(m)]
    else:
        a = [[1 + r.below(100) for _ in range(n)] for _ in range(m)]
        c = [[111 - a[i][j] + (r.below(21) - 10) for j in range(n)] for i in range(m)]
    b = [capacity(sum(a[i]), m, kappa_pct) for i in range(m)]
    return from_arrays(c, a, b)


# ---------------------------------------------------------------------------------------------------------------------------------
# Handbeispiele (von Hand nachrechenbar; Zahlen und Zertifikate in tests/test_handbeispiele.py)
H1 = Instance(c=((4, 7, 1, 8), (5, 2, 1, 8)), a=((1, 2, 2, 3), (2, 4, 2, 1)), b=(5, 4))
G2 = Instance(c=((4, 5, 3, 9, 2), (6, 6, 9, 6, 8)), a=((1, 1, 2, 1, 2), (2, 1, 2, 2, 1)), b=(5, 2))
G3 = Instance(c=((3, 2, 1, 1), (2, 6, 7, 2)), a=((3, 2, 4, 1), (1, 1, 1, 4)), b=(3, 6))
G4 = Instance(c=H1.c, a=H1.a, b=(7, 8))

FIXED_INSTANCES = {
    "H1": H1,
    "G2": G2,
    "G3": G3,
    "G4": G4,
}
FIXED_TITLES = {
    "H1": "Lehrbeispiel H1: 4 Fahrten, 2 Fahrzeuge",
    "G2": "Gegenbeispiel G2: 5 Fahrten, 2 Fahrzeuge",
    "G3": "Lücke ganz geschlossen G3: 4 Fahrten, 2 Fahrzeuge",
    "G4": "Lockere Kapazität G4: keine LP-Lücke",
}
INSTANCE_CHOICES = ("H1", "G2", "G3", "G4", "Zufall Typ C", "Zufall Typ D")


def build_instance(choice: str, kappa_pct: int, n: int, m: int, seed: int) -> Instance:
    """Instanz zur Auswahl der Seitenleiste: ein Handbeispiel (n, m, Kapazität und Zufalls-Seed gelten dort nicht) oder eine Zufallsinstanz."""
    if choice in FIXED_INSTANCES:
        return FIXED_INSTANCES[choice]
    if choice == "Zufall Typ C":
        return make_instance("C", kappa_pct, n, m, seed)
    if choice == "Zufall Typ D":
        return make_instance("D", kappa_pct, n, m, seed)
    raise ValueError(f"unbekannte Instanz {choice!r}")
