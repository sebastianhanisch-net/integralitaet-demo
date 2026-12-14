"""Aussagen der README und der App: jede Zahl wird hier aus den eingefrorenen Zeilen (ing_tables.json) und aus Live-Rechnungen neu bestimmt.

Zwei Wege: die Auswertungsfunktionen der App (`ing_tables.gap_stats` usw.) und eine eigene, unabhängige Zählung über die Rohzeilen. Ganze Zahlen exakt, Prozentwerte in Bändern.
Zähleinheit überall: Instanzen. Jede Ausnahme steht im selben Test wie die Regel (keine Aussage über Zellen, die nicht gemessen sind)."""

import math
import statistics

import pytest

import ing_constants as C
import ing_enum as N
import ing_evaluation as ev
import ing_exact as E
import ing_search as S
import ing_tables as T
from ing_scenario import FIXED_INSTANCES, make_instance

TABLES = T.load_tables()
R = T.part_rows("raster", TABLES)
G = T.part_rows("groesse", TABLES)
B = T.part_rows("bloecke", TABLES)
TOL = 1e-6


def _gap_rows(rows):
    return [r for r in rows if r["state"] == "optimal" and r["ip"] - r["lp"] > TOL]


def _share(r):
    return 100.0 * (r["dA"] - r["lp"]) / (r["ip"] - r["lp"])


# --- Raster n = 20 ---------------------------------------------------------------------------------------------------------------------------

def test_raster_counts_over_all_640_instances():
    st = T.gap_stats(R)
    gap = _gap_rows(R)
    assert (len(R), st["proven"], st["unproven"], st["ip_infeasible"], st["lp_infeasible"]) == (640, 640, 0, 0, 0)
    assert (len(gap), sum(1 for r in gap if r["dA"] - r["lp"] > TOL)) == (622, 622) == (st["lp_gap"], st["dA_gt_lp"])
    assert sum(1 for r in R if abs(r["dA"] - r["ip"]) <= TOL) == 228 == st["dA_eq_ip"]
    assert sum(1 for r in R if math.ceil(r["dA"] - TOL) == r["ip"]) == 254 == st["ceil_dA_eq_ip"]
    assert sum(1 for r in R if math.ceil(r["lp"] - TOL) == r["ip"]) == 40 == st["ceil_lp_eq_ip"]
    shares = [_share(r) for r in gap]
    assert sum(shares) / len(shares) == pytest.approx(85.9, abs=0.05) and statistics.median(shares) == pytest.approx(88.4, abs=0.05) and min(shares) == pytest.approx(45.6, abs=0.05)
    assert st["share_mean"] == pytest.approx(85.9, abs=0.05) and st["share_median"] == pytest.approx(88.4, abs=0.05) and st["share_min"] == pytest.approx(45.6, abs=0.05)


def test_raster_by_type():
    c, d = T.gap_stats(T.select(R, typ="C")), T.gap_stats(T.select(R, typ="D"))
    assert (c["lp_gap"], c["dA_eq_ip"], c["ceil_dA_eq_ip"]) == (302, 211, 225)
    assert (d["lp_gap"], d["dA_eq_ip"], d["ceil_dA_eq_ip"]) == (320, 17, 29)
    assert c["share_mean"] == pytest.approx(93.8, abs=0.05) and c["share_median"] == pytest.approx(100.0, abs=0.05)
    assert d["share_mean"] == pytest.approx(78.4, abs=0.05) and d["share_median"] == pytest.approx(78.0, abs=0.05)


def test_raster_exceptions_without_lp_gap_are_the_named_ones():
    """18 Instanzen ohne LP-Lücke, alle Typ C, m = 3: 1 bei Kapazität 100 %, 17 bei 120 % (dort ist nichts zu schließen)."""
    none = [r for r in R if r["ip"] - r["lp"] <= TOL]
    assert len(none) == 18 and all(r["typ"] == "C" and r["m"] == 3 for r in none)
    assert sum(1 for r in none if r["kappa"] == 100) == 1 and sum(1 for r in none if r["kappa"] == 120) == 17
    assert ev.raster_exceptions({f"{t}{m}{k}": T.gap_stats(T.select(R, typ=t, m=m, kappa=k)) for t in "CD" for m in (3, 5) for k in C.RASTER_KAPPA}) == []


def test_raster_typ_d_is_seldom_closed_at_every_capacity():
    for m in (3, 5):
        for k in C.RASTER_KAPPA:
            st = T.gap_stats(T.select(R, typ="D", m=m, kappa=k))
            assert st["dA_eq_ip"] <= 4, (m, k)
    assert T.gap_stats(T.select(R, typ="D", m=3, kappa=80))["dA_eq_ip"] == 0 and T.gap_stats(T.select(R, typ="D", m=5, kappa=80))["dA_eq_ip"] == 0


# --- Größenreihen ----------------------------------------------------------------------------------------------------------------------------

def test_size_series_totals():
    st = T.gap_stats(G)
    assert (len(G), st["proven"], st["ip_infeasible"], st["unproven"], st["lp_infeasible"]) == (512, 480, 3, 29, 0)
    both = T.gap_stats(R + G)
    assert (both["total"], both["proven"], both["lp_gap"], both["dA_gt_lp"], both["dA_eq_ip"]) == (1152, 1120, 1094, 1094, 404)
    assert both["share_mean"] == pytest.approx(85.1, abs=0.05) and both["share_min"] == pytest.approx(29.6, abs=0.05)
    assert not [r for r in R + G if r["state"] == "optimal" and r["ip"] - r["lp"] > TOL and r["dA"] - r["lp"] <= TOL]  # keine Instanz mit LP-Lücke und D_A = LP in den GAP-Tabellen
    assert len({x["seed"] for x in R + G}) == 1152  # alle Zufalls-Seeds verschieden
    assert (len(R), len(G)) == (640, 512)           # das Raster (n = 20) macht 640 der 1.152 Instanzen aus
    unproven = [x for x in R + G if x["state"] in ("zeitlimit", "unklar")]
    assert len(unproven) == 29 and {x["typ"] for x in unproven} == {"D"}   # die nicht bewiesenen sind alle Typ D


def test_dB_equals_lp_in_every_table_row_to_the_stored_digits():
    assert T.gap_stats(R + G)["n_dB"] == 1152 and T.gap_stats(R + G)["max_dev_dB"] <= 1e-8  # Werte mit 9 Nachkommastellen gespeichert


def _series(rows, **flt):
    return [T.gap_stats(T.select(rows, n=n, **flt)) for n in C.SIZE_N]


def test_m3_series_mixed_types_and_capacities():
    s = _series(G, m=3)
    assert [x["proven"] for x in s] == [78, 80, 80, 79] and [x["unproven"] for x in s] == [0, 0, 0, 1] and [x["ip_infeasible"] for x in s] == [2, 0, 0, 0]
    assert [x["rel_lp_gap"] for x in s] == pytest.approx([6.824, 2.113, 0.667, 0.197], abs=0.0006)
    assert [x["rel_lag_gap"] for x in s] == pytest.approx([0.801, 0.431, 0.144, 0.050], abs=0.0006)
    assert [x["share_mean"] for x in s] == pytest.approx([88.8, 81.3, 78.8, 74.2], abs=0.05)
    assert [x["abs_lag_gap"] for x in s] == pytest.approx([4.02, 3.98, 2.58, 1.74], abs=0.005)
    assert [x["dA_eq_ip"] for x in s] == [34, 27, 22, 21]
    assert T.steps_down([x["rel_lp_gap"] for x in s]) == (3, 3) and T.steps_down([x["rel_lag_gap"] for x in s]) == (3, 3) and T.steps_down([x["share_mean"] for x in s]) == (3, 3)
    assert T.steps_down([x["abs_lag_gap"] for x in s]) == (3, 3)


def test_the_share_does_not_fall_in_every_cell_named_exceptions():
    """Typ C bei Kapazität 100 % (m = 3) und Typ D bei 100 % (m = 3): der Anteil sinkt nicht in jedem Schritt."""
    c100 = _series(G, m=3, typ="C", kappa=100)
    assert [x["share_mean"] for x in c100] == pytest.approx([94.7, 95.2, 92.0, 94.9], abs=0.05) and T.steps_down([x["share_mean"] for x in c100]) == (1, 3)
    d100 = _series(G, m=3, typ="D", kappa=100)
    assert [x["share_mean"] for x in d100] == pytest.approx([85.3, 70.6, 71.9, 59.3], abs=0.05) and T.steps_down([x["share_mean"] for x in d100]) == (2, 3)
    # dagegen in jeder dieser Zellen m = 3 mit Typ und Kapazität gemischt oder einzeln gezählt, wo der Anteil in allen drei Schritten sinkt:
    for flt in (dict(typ="C"), dict(typ="D"), dict(kappa=80), dict(typ="C", kappa=80), dict(typ="D", kappa=80)):
        assert T.steps_down([x["share_mean"] for x in _series(G, m=3, **flt)]) == (3, 3), flt


def test_m3_types_separately():
    c, d = _series(G, m=3, typ="C"), _series(G, m=3, typ="D")
    assert [x["share_mean"] for x in c] == pytest.approx([94.4, 90.7, 88.9, 87.7], abs=0.05)
    assert [x["share_mean"] for x in d] == pytest.approx([83.7, 72.4, 69.0, 61.7], abs=0.05)
    assert [x["dA_eq_ip"] for x in d] == [8, 4, 1, 0] and [x["proven"] for x in d] == [40, 40, 40, 39]


def test_m5_typ_c_is_complete_and_typ_d_is_not():
    c = _series(G, m=5, typ="C")
    assert [x["proven"] for x in c] == [23, 24, 24, 24] and [x["ip_infeasible"] for x in c] == [1, 0, 0, 0]
    assert [x["rel_lp_gap"] for x in c] == pytest.approx([13.236, 4.494, 1.573, 0.475], abs=0.0006)
    assert [x["rel_lag_gap"] for x in c] == pytest.approx([0.438, 0.219, 0.146, 0.072], abs=0.0006)
    assert [x["share_mean"] for x in c] == pytest.approx([97.2, 96.4, 94.0, 88.4], abs=0.05)
    d = _series(G, m=5, typ="D")
    assert [x["proven"] for x in d] == [24, 24, 18, 2] and [x["unproven"] for x in d] == [0, 0, 6, 22]


def test_m5_mixed_series_is_flagged_as_not_comparable():
    s = [dict(n=n, st=_series(G, m=5)[k]) for k, n in enumerate(C.SIZE_N)]
    assert [x["st"]["proven"] for x in s] == [47, 48, 42, 26]
    kind, text = ev.verdict_size(s, "m = 5")
    assert kind == "warning" and "zwischen 26 und 48" in text


def test_unproven_instances_are_only_typ_d_with_n_40_or_80():
    cells = sorted({(r["typ"], r["kappa"], r["m"], r["n"]) for r in G if r["state"] == "zeitlimit"})
    assert cells == [("D", 80, 5, 40), ("D", 80, 5, 80), ("D", 100, 3, 80), ("D", 100, 5, 40), ("D", 100, 5, 80)]
    assert sum(1 for r in G if r["state"] == "zeitlimit") == 29


def test_infeasible_instances_have_a_lp_and_an_empty_hull():
    rows = [r for r in G if r["state"] == "unzulaessig"]
    assert len(rows) == 3 and all(r["typ"] == "C" and r["kappa"] == 80 and r["n"] == 10 and r["leer"] == 1 and r["lp"] is not None for r in rows)
    assert sorted(r["m"] for r in rows) == [3, 3, 5]
    assert sum(r["leer"] for r in R + G) == 3  # in diesen Tabellen gibt es keine leere Hülle bei zulässigem IP; die Umkehrung ist nicht allgemein gezeigt
    # die Zeilen live nachgerechnet: LP zulässig, IP unzulässig (milp und Aufzählung), Hülle leer
    for r in rows:
        inst = make_instance(r["typ"], r["kappa"], r["n"], r["m"], r["seed"])
        assert E.lp_bound(inst) is not None and E.ip_milp(inst)[1] == "unzulaessig" and N.dual_A_enum(inst) is None


# --- Teilproblem (Experiment 2) -------------------------------------------------------------------------------------------------------------

def test_subproblem_counts():
    c, d = TABLES["teilproblem"]
    assert (c["typ"], d["typ"]) == ("C", "D") and (c["n"], c["m"], c["kappa"]) == (20, 3, 90)
    assert (c["rucksaecke"], c["a_lp_gt_int"], d["a_lp_gt_int"]) == (1500, 1377, 1477)
    assert c["a_rel_mean"] * 100 == pytest.approx(2.83, abs=0.005) and d["a_rel_mean"] * 100 == pytest.approx(5.35, abs=0.005)
    assert (c["b_vectors"], c["b_nonintegral"], c["b_valuediff"], d["b_vectors"], d["b_nonintegral"], d["b_valuediff"]) == (500, 0, 0, 500, 0, 0)
    assert (c["u_instances"], c["u_LA_gt_lp"], c["u_relaxed_eq_lp"], d["u_LA_gt_lp"], d["u_relaxed_eq_lp"]) == (20, 12, 20, 19, 20)
    assert 100 * 1377 / 1500 == pytest.approx(91.8, abs=0.05) and 100 * 1477 / 1500 == pytest.approx(98.5, abs=0.05)


# --- Blockfamilie (Experiment 4, Reiter Blöcke) ------------------------------------------------------------------------------------------

def test_block_family_counts():
    s = [T.block_stats(T.select(B, n=n)) for n in C.BLOCK_N]
    assert all(x["proven"] == 40 and x["lp_gap"] == 40 and x["max_nfrac"] == 2 for x in s)
    assert [x["share_mean"] for x in s] == pytest.approx([55.0, 74.5, 93.1, 97.4, 99.2], abs=0.05)
    assert [x["rel_lp_gap"] for x in s] == pytest.approx([3.43, 2.43, 2.53, 2.25, 2.21], abs=0.005)
    assert [x["rel_lag_gap"] for x in s] == pytest.approx([1.403, 0.557, 0.169, 0.051, 0.018], abs=0.0006)
    assert T.steps_down([x["share_mean"] for x in s]) == (0, 4) and T.steps_down([x["rel_lag_gap"] for x in s]) == (4, 4)
    assert T.steps_down([x["rel_lp_gap"] for x in s]) == (3, 4)  # die LP-Lücke fällt nicht in jedem Schritt (Ausnahme: n = 10 auf 20)


# --- Suche (Experiment 5) ----------------------------------------------------------------------------------------------------------------

def test_tiny_family_search_counts_and_the_one_counterexample():
    s = TABLES["suche"]
    f1 = {k: sum(r[k] for r in s["familie1"]) for k in ("instanzen", "zulaessig", "lp_luecke", "dA_gt_lp", "dA_eq_lp")}
    f2 = {k: sum(r[k] for r in s["familie2"]) for k in ("instanzen", "zulaessig", "lp_luecke", "dA_gt_lp", "dA_eq_lp")}
    assert f1 == dict(instanzen=10000, zulaessig=8696, lp_luecke=4089, dA_gt_lp=4089, dA_eq_lp=0)
    assert f2 == dict(instanzen=13500, zulaessig=8704, lp_luecke=3225, dA_gt_lp=3224, dA_eq_lp=1)
    assert len(s["gegenbeispiele"]) == 1
    g = s["gegenbeispiele"][0]
    assert g["seed"] == 9_952_094 and g["ip"] == 29 and g["lp"] == 25.0 and g["dA"] == 25.0
    assert [r for r in s["familie2"] if r["dA_eq_lp"]] == [dict(unterfamilie="a in {1,2}, b in 2..5", n=5, m=2, instanzen=1500, zulaessig=1069, lp_luecke=294, dA_gt_lp=293, dA_eq_lp=1, dA_eq_ip=1043)]


def test_the_counterexample_seed_rebuilds_the_handbook_instance_g2():
    seed, inst = S.tiny_family2(1, 5, 2, 94)
    assert seed == 9_952_094 and inst == FIXED_INSTANCES["G2"]
    info = S.classify(inst)
    assert info["ip"] == 29 and info["lp"] == pytest.approx(25.0) and info["dA"] == pytest.approx(25.0) and info["dB"] == pytest.approx(25.0) and not info["dA_gt_lp"]


# --- Handbeispiele und Presets (Texte der Hilfen) ----------------------------------------------------------------------------------------

def test_preset_help_numbers_match_the_handbook_values():
    ex = {k: ev.solve_exact(v) for k, v in FIXED_INSTANCES.items()}
    assert (ex["H1"].lp, ex["H1"].dA, ex["H1"].ip) == (pytest.approx(15.5), pytest.approx(17.5), 20.0)
    assert ex["G2"].ip - ex["G2"].lp == pytest.approx(4.0) and ex["G2"].dA == pytest.approx(ex["G2"].lp)
    assert (ex["G3"].dA, ex["G3"].ip, ex["G3"].lp) == (pytest.approx(12.0), 12.0, pytest.approx(11.5))
    assert (ex["G4"].lp, ex["G4"].ip) == (pytest.approx(15.0), 15.0) and FIXED_INSTANCES["G4"].b == (7, 8)
    assert "15,5" in C.PRESET_HELP[next(k for k in C.PRESET_HELP if k.startswith("Lehrbeispiel"))] and "17,5" in C.PRESET_HELP[next(k for k in C.PRESET_HELP if k.startswith("Lehrbeispiel"))]


def test_the_dual_with_lp_knapsack_at_the_lp_prices_equals_the_lp_on_every_handbook_instance():
    """Mechanismus hinter Geoffrion (Experiment 2): an den Preisen u* der LP ist Σu − Σ LP-Schranken der Rucksäcke gleich der LP; mit ganzzahligem Rucksack liegt L_A(u*) darüber oder gleich."""
    for name, inst in FIXED_INSTANCES.items():
        sol = E.lp_solution(inst)
        rows = ev.subproblem_values(inst, sol["u"])
        lp_side = float(sum(sol["u"])) - sum(r["lpb"] for r in rows)
        int_side = float(sum(sol["u"])) - sum(r["int"] for r in rows)
        assert lp_side == pytest.approx(sol["value"], abs=1e-7), name
        assert int_side >= sol["value"] - 1e-7, name


def test_the_wording_of_the_hull_is_relaxed_not_unrelaxed():
    """Gegenlesen A1: Geoffrion-Schnitt mit den relaxierten Bedingungen; der alte Wortlaut der Planung („nicht relaxierten“ als Schnittpartner) steht nirgends."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for name in ("app.py", "README.md", "ing_dual.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "geschnitten mit den nicht relaxierten" not in text, name
    for name in ("app.py", "README.md"):
        assert "geschnitten mit den relaxierten (dualisierten)" in (root / name).read_text(encoding="utf-8").replace("*", ""), name
