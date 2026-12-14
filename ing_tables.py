"""Eingefrorene Messtabellen (ing_tables.json, Erzeuger tools/ing_make_tables.py) und ihre Auswertung zu Zählungen und Mitteln.

Die Datei enthält je Instanz eine Zeile (nicht fertige Mittel): alle Zahlen der App und der README werden hier aus den Zeilen gerechnet, die Tests rechnen sie nach.
Zähleinheit überall: Instanzen. Schwellen: LP-Lücke IP - LP > 1e-6; D_A > LP heißt D_A - LP > 1e-6; D_A = IP heißt |D_A - IP| <= 1e-6; aufgerundet heißt ceil(Wert - 1e-6)."""

import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import median

TABLES_PATH = Path(__file__).with_name("ing_tables.json")
TOL = 1e-6


@lru_cache(maxsize=1)
def load_tables() -> dict:
    return json.loads(TABLES_PATH.read_text(encoding="utf-8"))


def part_rows(part: str, tables: dict | None = None) -> list[dict]:
    """Zeilen eines Tabellenteils als Wörterbücher (Spaltenname -> Wert)."""
    t = (tables or load_tables())[part]
    return [dict(zip(t["cols"], row)) for row in t["rows"]]


def select(rows, **flt) -> list[dict]:
    """Zeilen, deren Felder allen Filtern entsprechen; ein Filterwert darf eine Liste oder ein Tupel erlaubter Werte sein."""
    out = []
    for r in rows:
        ok = True
        for key, want in flt.items():
            if isinstance(want, (list, tuple, set, frozenset)):
                ok = ok and r[key] in want
            else:
                ok = ok and r[key] == want
        if ok:
            out.append(r)
    return out


def ceil_tol(x: float) -> int:
    return math.ceil(x - TOL)


def gap_stats(rows: list[dict]) -> dict:
    """Kennzahlen einer Menge von GAP-Zeilen. Anteil und Lücken nur über bewiesene Instanzen (state = optimal)."""
    total = len(rows)
    lp_infeasible = sum(1 for r in rows if r["state"] == "lp-unzulaessig")
    ip_infeasible = sum(1 for r in rows if r["state"] == "unzulaessig")
    unproven = sum(1 for r in rows if r["state"] in ("zeitlimit", "unklar"))
    proven = [r for r in rows if r["state"] == "optimal"]
    gap = [r for r in proven if r["ip"] - r["lp"] > TOL]
    shares = [100.0 * (r["dA"] - r["lp"]) / (r["ip"] - r["lp"]) for r in gap]
    out = dict(
        total=total, lp_infeasible=lp_infeasible, ip_infeasible=ip_infeasible, unproven=unproven, proven=len(proven),
        lp_gap=len(gap),
        dA_gt_lp=sum(1 for r in gap if r["dA"] - r["lp"] > TOL),
        dA_eq_ip=sum(1 for r in proven if abs(r["dA"] - r["ip"]) <= TOL),
        ceil_dA_eq_ip=sum(1 for r in proven if ceil_tol(r["dA"]) == round(r["ip"])),
        ceil_lp_eq_ip=sum(1 for r in proven if ceil_tol(r["lp"]) == round(r["ip"])),
        shares=shares,
        share_mean=sum(shares) / len(shares) if shares else None,
        share_median=median(shares) if shares else None,
        share_min=min(shares) if shares else None,
        rel_lp_gap=_mean([100.0 * (r["ip"] - r["lp"]) / r["ip"] for r in proven]),
        rel_lag_gap=_mean([100.0 * (r["ip"] - r["dA"]) / r["ip"] for r in proven]),
        abs_lp_gap=_mean([r["ip"] - r["lp"] for r in proven]),
        abs_lag_gap=_mean([r["ip"] - r["dA"] for r in proven]),
    )
    devs = [abs(r["dB"] - r["lp"]) for r in rows if r.get("dB") is not None and r.get("lp") is not None]
    out["max_dev_dB"] = max(devs) if devs else None
    out["n_dB"] = len(devs)
    return out


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def histogram(shares: list[float], width: int = 10) -> list[tuple[str, int]]:
    """Verteilung des geschlossenen Anteils in Klassen der Breite `width` Prozentpunkte; 100 % bildet eine eigene Klasse (Lücke ganz geschlossen)."""
    bins = []
    for lo in range(0, 100, width):
        cnt = sum(1 for s in shares if lo <= s < lo + width and s < 100.0 - 1e-6)
        bins.append((f"{lo} bis unter {lo + width}", cnt))
    bins.append(("100 (ganz geschlossen)", sum(1 for s in shares if s >= 100.0 - 1e-6)))
    return bins


def steps_down(values: list[float | None]) -> tuple[int, int]:
    """(Zahl der Schritte, in denen der Wert sinkt, Zahl der Schritte) für eine Reihe in aufsteigender Größe; fehlende Werte ergeben keinen Schritt."""
    steps = 0
    down = 0
    for x, y in zip(values, values[1:]):
        if x is None or y is None:
            continue
        steps += 1
        down += int(y < x)
    return down, steps


def block_stats(rows: list[dict]) -> dict:
    """Kennzahlen der Blockfamilie (Maximierung) für eine Menge von Zeilen derselben Blockzahl: relative Lücken in Prozent des Optimums, Anteil, größte Zahl gebrochener Blöcke."""
    proven = [r for r in rows if r["state"] == "optimal"]
    gap = [r for r in proven if r["lp"] - r["opt"] > TOL]
    shares = [100.0 * (r["lp"] - r["dual"]) / (r["lp"] - r["opt"]) for r in gap]
    return dict(
        instances=len(rows), proven=len(proven), lp_gap=len(gap),
        rel_lp_gap=_mean([100.0 * (r["lp"] - r["opt"]) / r["opt"] for r in proven]),
        rel_lag_gap=_mean([100.0 * (r["dual"] - r["opt"]) / r["opt"] for r in proven]),
        abs_lag_gap=_mean([r["dual"] - r["opt"] for r in proven]),
        share_mean=_mean(shares), max_nfrac=max((r["nfrac"] for r in proven), default=None),
    )
