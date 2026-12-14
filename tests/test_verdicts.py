"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle der Art und jede im Text genannte Zahl steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, nicht Zufalls-Seeds."""

import math

import pytest

import ing_evaluation as ev


def _ex(lp=15.5, dA=17.5, dB=15.5, ip=20.0, ip_state="optimal", empty=False):
    return ev.Exact(lp=lp, dA=dA, dA_empty=empty, dA_converged=True, dB=dB, ip=ip, ip_state=ip_state)


def test_number_format_uses_the_decimal_comma_and_integers_without_places():
    assert ev.de(17.5) == "17,50" and ev.de(20.0) == "20" and ev.de(float("inf")) == "+∞" and ev.de(None) == "–"
    assert ev.pct(44.444) == "44,4 %" and ev.pct(0.1234, 3) == "0,123 %"


def test_prices_success_names_all_numbers():
    kind, text = ev.verdict_prices(_ex())
    assert kind == "success"
    assert "D_B = 15,50" in text and "LP = 15,50" in text
    assert "2 über der LP" in text and "44,4 %" in text and "2 ÷ 4,50" in text  # (17,5 - 15,5) ÷ (20 - 15,5)
    assert "Optimum 20 liegt 2,50 über D_A" in text
    assert "⌈LP⌉ = 16" in text and "⌈D_A⌉ = 18" in text and "ungleich dem Optimum 20" in text


def test_prices_rounding_text_says_equal_when_the_rounded_dual_hits_the_optimum():
    kind, text = ev.verdict_prices(_ex(lp=11.5, dA=12.0, dB=11.5, ip=12.0))
    assert kind == "success" and "⌈D_A⌉ = 12 (gleich dem Optimum 12)" in text and "100,0 %" in text


def test_prices_no_effect_case_is_a_warning_and_says_it_is_no_law():
    kind, text = ev.verdict_prices(_ex(lp=25.0, dA=25.0, dB=25.0, ip=29.0))
    assert kind == "warning" and "Kein Effekt" in text and "LP-Lücke von 4 bleibt offen" in text and "nicht in jeder Instanz" in text


def test_prices_without_lp_gap_is_info():
    kind, text = ev.verdict_prices(_ex(lp=15.0, dA=15.0, dB=15.0, ip=15.0))
    assert kind == "info" and "Keine LP-Lücke" in text


def test_prices_threshold_of_the_lp_gap_is_one_millionth():
    assert ev.verdict_prices(_ex(lp=15.0, dA=15.0, dB=15.0, ip=15.0 + 1e-7))[0] == "info"
    assert ev.verdict_prices(_ex(lp=15.0, dA=15.0 + 5e-7, dB=15.0, ip=16.0))[0] == "warning"   # D_A - LP <= 1e-6: kein Effekt
    assert ev.verdict_prices(_ex(lp=15.0, dA=15.0 + 2e-6, dB=15.0, ip=16.0))[0] == "success"


def test_prices_infeasible_cases():
    kind, text = ev.verdict_prices(_ex(lp=None, dA=math.inf, dB=math.inf, ip=None, ip_state="unzulaessig"))
    assert kind == "warning" and "LP-Relaxation ist unzulässig" in text
    kind, text = ev.verdict_prices(_ex(lp=14.0, dA=math.inf, dB=14.0, ip=None, ip_state="unzulaessig", empty=True))
    assert kind == "warning" and "LP = 14" in text and "+∞" in text and "Umkehrung ist nicht gezeigt" in text
    kind, text = ev.verdict_prices(_ex(lp=14.0, dA=16.0, dB=14.0, ip=None, ip_state="unzulaessig"))
    assert kind == "warning" and "Hülle nicht leer" in text and "D_A = 16" in text


def test_prices_unproven_optimum_is_a_warning_and_never_called_the_optimum():
    kind, text = ev.verdict_prices(_ex(ip=21.0, ip_state="zeitlimit"))
    assert kind == "warning" and "nicht bewiesen" in text and "beste gefundene Lösung 21" in text


def test_path_verdict_names_both_distances_and_the_rule_that_the_path_is_not_a_property():
    paths = {"A": {"L": [1.0, 2.0], "best": [1.0, 2.0]}, "B": {"L": [3.0], "best": [3.0]}}
    kind, text = ev.verdict_path(_ex(), paths, 100)
    assert kind == "info"
    assert "A: bestes L_A nach 2 Auswertungen 2" in text and "Abstand zu D_A (17,50): 15,50" in text
    assert "B: bestes L_B nach 1 Auswertungen 3" in text and "Abstand zu D_B (15,50): 12,50" in text
    assert "höchstens 100 Auswertungen" in text and "hängt auch von Schrittregel, Startpunkt und der Form der jeweiligen Funktion ab" in text and "nicht die Wege" in text
    assert ev.verdict_path(_ex(), {}, 10)[1].startswith("Kein Weg")


def test_subproblem_verdict_counts_machines_above_and_names_the_worst():
    rows = [dict(machine=1, int=2.0, lpb=7 / 3), dict(machine=2, int=6.0, lpb=6.0)]
    kind, text = ev.verdict_subproblem(rows, 0, 1, 0)
    assert kind == "success" and "Bei 1 von 2 Maschinen" in text and "Maschine 1: 2,33 gegen 2" in text and "0,33 mehr" in text
    assert "fehlt die Ganzzahligkeitseigenschaft" in text and "ganzzahlig und ihr Wert gleich" in text
    kind, text = ev.verdict_subproblem([dict(machine=1, int=2.0, lpb=2.0)], 0, 1, 0)
    assert kind == "info" and "ein Fall ohne Effekt" in text
    assert "nicht ganzzahlig in 3 von 5, Wert verschieden in 2" in ev.verdict_subproblem(rows, 3, 5, 2)[1]


def _stats(**kw):
    base = dict(total=40, lp_infeasible=0, ip_infeasible=0, unproven=0, proven=40, lp_gap=40, dA_gt_lp=40, dA_eq_ip=10, ceil_dA_eq_ip=30, ceil_lp_eq_ip=5,
                share_mean=80.0, share_median=85.0, share_min=20.0)
    base.update(kw)
    return base


def test_raster_verdict_counts_and_names_the_exceptions():
    kind, text = ev.verdict_raster(_stats(), "C", 100, 3, 20, [], 16, 640)
    assert kind == "success"
    assert "Typ C, n = 20, m = 3, Kapazität 100 %" in text and "LP-Lücke in 40 von 40" in text and "D_A liegt über der LP in 40 von 40" in text
    assert "D_A trifft das Optimum in 10 von 40" in text and "⌈D_A⌉ = Optimum in 30" in text and "⌈LP⌉ = Optimum in 5" in text
    assert "im Mittel 80,0 %" in text and "Median 85,0 %" in text and "kleinster 20,0 %" in text
    assert "(16 Zellen, 640 Instanzen) gibt es keine Instanz mit LP-Lücke und D_A = LP" in text
    kind, text = ev.verdict_raster(_stats(dA_gt_lp=38), "D", 90, 5, 20, ["Typ D, m = 5, Kapazität 90 %: D_A > LP nur in 38 von 40"], 16, 640)
    assert kind == "warning" and "Ausnahme im Raster (16 Zellen, 640 Instanzen): Typ D, m = 5, Kapazität 90 %: D_A > LP nur in 38 von 40" in text


def test_raster_verdict_reports_infeasible_and_unproven_instances_separately():
    kind, text = ev.verdict_raster(_stats(proven=33, lp_gap=33, dA_gt_lp=33, lp_infeasible=2, ip_infeasible=3, unproven=2), "C", 80, 3, 20, [], 16, 640)
    assert "33 mit bewiesenem Optimum" in text and "2 mit unzulässiger LP" in text and "3 mit zulässiger LP, aber unzulässigem IP" in text and "2 nicht bewiesen (Zeitgrenze), ausgeschlossen" in text
    assert ev.verdict_raster(_stats(proven=0, lp_gap=0), "C", 80, 3, 20, [], 16, 640)[0] == "warning"
    kind, text = ev.verdict_raster(_stats(lp_gap=0, dA_gt_lp=0), "C", 120, 3, 20, [], 16, 640)
    assert kind == "info" and "in keiner Instanz gibt es eine LP-Lücke" in text


def test_raster_exceptions_lists_only_cells_with_a_gap_and_no_effect():
    cells = {"A": _stats(), "B": _stats(dA_gt_lp=37), "C": _stats(lp_gap=0, dA_gt_lp=0)}
    assert ev.raster_exceptions(cells) == ["B: D_A > LP nur in 37 von 40"]


def _size_series(lp_gaps, lag_gaps, shares, ns=(10, 20, 40, 80)):
    return [dict(n=n, st=dict(proven=20, unproven=0, rel_lp_gap=a, rel_lag_gap=b, share_mean=s, abs_lag_gap=1.0 + 0.5 * k, dA_eq_ip=10 - k))
            for k, (n, a, b, s) in enumerate(zip(ns, lp_gaps, lag_gaps, shares))]


def test_size_verdict_counts_the_steps_and_names_an_exception_to_falling():
    kind, text = ev.verdict_size(_size_series([4.0, 2.0, 1.0, 0.5], [0.4, 0.2, 0.1, 0.05], [90.0, 85.0, 80.0, 70.0]), "m = 3")
    assert kind == "info"
    assert "von n = 10 (20 bewiesene Instanzen) bis n = 80 (20)" in text
    assert "relative LP-Lücke von 4,000 % auf 0,500 % (in 3 von 3 Schritten)" in text and "Lagrange-Lücke von 0,400 % auf 0,050 % (in 3 von 3 Schritten)" in text
    assert "zwischen 1 und 2,50 Kosteneinheiten" in text
    assert "von 90,0 % auf 70,0 % und sinkt in 3 von 3 Schritten" in text and "bei n = 80 in 7 von 20" in text and "(bei n = 10: 10 von 20)" in text
    _, text = ev.verdict_size(_size_series([4.0, 2.0, 1.0, 0.5], [0.4, 0.2, 0.1, 0.05], [90.0, 85.0, 87.0, 70.0]), "m = 3")
    assert "sinkt in 2 von 3 Schritten" in text


def test_size_verdict_names_unproven_instances_and_refuses_with_too_little_data():
    series = _size_series([4.0, 2.0, 1.0, 0.5], [0.4, 0.2, 0.1, 0.05], [90.0, 85.0, 80.0, 70.0])
    series[2]["st"]["unproven"] = 3
    assert "in keinem Mittel enthalten: 3 Instanz(en)" in ev.verdict_size(series, "x")[1]
    for s in series[1:]:
        s["st"]["proven"] = 0
    assert ev.verdict_size(series, "x")[0] == "warning"


def test_size_verdict_warns_when_the_proven_instances_shrink_with_n():
    series = _size_series([4.0, 2.0, 1.0, 0.5], [0.4, 0.2, 0.1, 0.05], [90.0, 85.0, 80.0, 70.0])
    assert ev.verdict_size(series, "x")[0] == "info"
    series[3]["st"]["proven"] = 18          # genau 90 % von 20: noch keine Warnung
    assert ev.verdict_size(series, "x")[0] == "info"
    series[3]["st"]["proven"] = 17
    kind, text = ev.verdict_size(series, "x")
    assert kind == "warning" and "zwischen 17 und 20" in text and "nur bedingt vergleichbar" in text


def test_block_verdict_names_range_and_fractional_blocks():
    series = [dict(n=n, st=dict(rel_lp_gap=g, rel_lag_gap=lag, share_mean=s, max_nfrac=f)) for n, g, lag, s, f in
              [(5, 3.0, 1.4, 55.0, 2), (80, 2.2, 0.02, 99.0, 2)]]
    kind, text = ev.verdict_blocks(series)
    assert kind == "info" and "von n = 5 bis n = 80 Blöcken" in text and "zwischen 2,20 % und 3,00 %" in text
    assert "von 1,400 % auf 0,020 %" in text and "von 55,0 % auf 99,0 %" in text and "höchstens 2 Blöcke gebrochen" in text


def test_false_claim_verdict_names_counts_and_says_no_rarity_claim():
    kind, text = ev.verdict_false_claim(1000, 1000, 4000, 3999, 1)
    assert kind == "warning" and "1000 von 1000" in text and "3999 von 4000" in text and "1 Instanz(en)" in text
    assert "keine Seltenheitsaussage" in text and "ein Gegenbeispiel genügt" in text


def test_infeasible_verdict_branches():
    assert "LP ist unzulässig" in ev.verdict_infeasible(_ex(lp=None, dA=math.inf, dB=math.inf, ip=None, ip_state="unzulaessig"), "C", 3)[1]
    assert "Zufalls-Seed 3" in ev.verdict_infeasible(_ex(), "C", 3)[1]
    assert ev.verdict_infeasible(_ex(ip=21.0, ip_state="zeitlimit"), "D", 4)[0] == "warning"
    kind, text = ev.verdict_infeasible(_ex(lp=14.0, dA=math.inf, dB=14.0, ip=None, ip_state="unzulaessig", empty=True), "C", 1)
    assert kind == "warning" and "leer" in text


def test_the_text_never_uses_forbidden_words():
    texts = [ev.verdict_prices(_ex())[1], ev.verdict_prices(_ex(lp=25.0, dA=25.0, dB=25.0, ip=29.0))[1]]
    for t in texts:
        for word in ("trägt", "tragen", "Tail", "Seed ", "läuft lokal"):
            assert word not in t


@pytest.mark.parametrize("kind", ["success", "info", "warning"])
def test_kinds_are_streamlit_methods(kind):
    import streamlit as st

    assert callable(getattr(st, kind))
