"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): kleinste Größen, Kapazität null, Gleichstände, Grenzen der Regler, unzulässige Instanzen."""

import numpy as np
import pytest

import ing_constants as C
import ing_dual as D
import ing_enum as N
import ing_evaluation as ev
import ing_exact as E
import ing_knapsack as KN
from ing_scenario import Instance, build_instance, capacity, make_instance


def test_one_job_one_machine():
    inst = Instance(c=((7,),), a=((3,),), b=(3,))
    assert E.ip_bruteforce(inst) == 7 and E.ip_milp(inst) == (7.0, "optimal") and E.lp_bound(inst) == pytest.approx(7.0)
    assert D.dual_A_cg(inst)["D"] == pytest.approx(7.0) and D.dual_B(inst)[0] == pytest.approx(7.0)


def test_exactly_two_jobs_and_two_machines():
    """n = 2, m = 2: der kleinste Fall mit Wahl; die Zweige für n < 2 dürfen nicht greifen."""
    inst = Instance(c=((1, 9), (5, 2)), a=((2, 2), (2, 2)), b=(2, 2))
    assert E.ip_bruteforce(inst) == 3
    assert D.dual_A_cg(inst)["D"] == pytest.approx(3.0) and N.dual_A_enum(inst) == pytest.approx(3.0)


def test_capacity_zero_makes_the_instance_infeasible_and_the_hull_empty():
    inst = Instance(c=((1, 2),), a=((1, 1),), b=(0,))
    assert E.ip_milp(inst)[1] == "unzulaessig" and E.ip_bruteforce(inst) is None
    assert E.lp_bound(inst) is None and D.dual_B(inst)[0] == float("inf")
    assert D.dual_A_cg(inst)["empty"] and N.dual_A_enum(inst) is None


def test_lp_feasible_but_integer_infeasible_has_an_empty_hull():
    """Zwei Aufträge zu je 2 Stunden, zwei Maschinen mit je 3 Stunden, aber beide Aufträge nur auf Maschine 1 erlaubt (Kosten der anderen hoch geht nicht: hier Verbrauch 4 > 3)."""
    inst = Instance(c=((1, 1), (1, 1)), a=((2, 2), (4, 4)), b=(3, 3))
    assert E.ip_bruteforce(inst) is None  # Maschine 1 nimmt nur einen Auftrag, Maschine 2 keinen
    assert E.lp_bound(inst) is not None  # geteilt: je 3/4 und 1/4 Auftrag
    assert D.dual_A_cg(inst)["empty"] and N.dual_A_enum(inst) is None and N.dual_A_lamspace(inst) is None


def test_the_unfeasible_demo_preset_is_lp_feasible_and_integer_infeasible_with_empty_hull():
    p = C.PRESETS["Unzulässig: leere Hülle (Typ C, n = 10, 80 %)"]
    inst = make_instance("C", p["kappa"], p["n"], p["m"], p["seed"])
    ex = ev.solve_exact(inst)
    assert ex.lp is not None and ex.ip_state == "unzulaessig" and ex.dA_empty and ex.dA == float("inf")
    assert N.dual_A_enum(inst) is None


def test_knapsack_ties_follow_the_documented_rule():
    """Gleicher Wert mit zwei Mengen: der spätere Auftrag bleibt draußen (feste Regel, plattformunabhängig)."""
    val, x = KN.knap_max(np.array([3.0, 3.0]), np.array([2, 2]), 2)
    assert val == 3.0 and list(x) == [1, 0]


def test_knapsack_with_nothing_worth_taking_and_zero_capacity():
    assert KN.knap_max(np.array([-1.0, -2.0]), np.array([1, 1]), 5)[0] == 0.0
    val, x = KN.knap_max(np.array([5.0]), np.array([1]), 0)
    assert val == 0.0 and list(x) == [0]
    assert KN.knap_lp_bound(np.array([5.0]), np.array([1]), 0) == 0.0


def test_capacity_rule_in_integers_and_both_ends_of_the_regulator():
    assert capacity(100, 3, 100) == 33 and capacity(100, 3, 80) == 26 and capacity(100, 3, 120) == 40
    for kappa in (C.KAPPA_MIN, C.KAPPA_MAX):
        for typ in ("C", "D"):
            for m in (C.M_MIN, C.M_MAX):
                inst = make_instance(typ, kappa, C.N_MIN, m, 1)
                assert inst.n == C.N_MIN and inst.m == m and all(b >= 0 for b in inst.b)


def test_instances_are_deterministic_and_the_families_follow_their_definition():
    assert make_instance("C", 100, 8, 3, 5) == make_instance("C", 100, 8, 3, 5)
    assert make_instance("C", 100, 8, 3, 5) != make_instance("C", 100, 8, 3, 6)
    c = make_instance("C", 100, 40, 3, 11)
    assert all(5 <= v <= 25 for row in c.a for v in row) and all(10 <= v <= 50 for row in c.c for v in row)
    d = make_instance("D", 100, 40, 3, 11)
    assert all(1 <= v <= 100 for row in d.a for v in row)
    assert all(abs(d.c[i][j] - (111 - d.a[i][j])) <= 10 for i in range(3) for j in range(40))
    with pytest.raises(ValueError):
        make_instance("X", 100, 5, 2, 0)
    with pytest.raises(ValueError):
        build_instance("unbekannt", 100, 5, 2, 0)


def test_dual_A_on_the_largest_live_instance_is_fast_and_consistent():
    """n = 20, m = 5 (größte Live-Instanz): Spaltengenerierung, Multiplikatorraum-Gegenprobe und Reihenfolge der Schranken (kein Zeitvergleich)."""
    inst = make_instance("C", 100, C.N_MAX, C.M_MAX, 3)
    cg = D.dual_A_cg(inst)
    lp = E.lp_bound(inst)
    assert cg["converged"] and not cg["empty"] and cg["D"] >= lp - 1e-6
    assert cg["D"] == pytest.approx(cg["best_L"], abs=1e-5)


def test_settings_with_the_handbook_choice_ignore_the_random_controls():
    a = ev.settings_instance(ev.Settings("G2", 20, 5, 120, 999))
    b = ev.settings_instance(ev.Settings("G2", 4, 2, 80, 0))
    assert a == b


def test_closed_share_is_undefined_without_lp_gap_or_with_empty_hull():
    g4 = ev.solve_exact(build_instance("G4", 100, 4, 2, 0))
    assert ev.closed_share(g4) is None  # IP = LP
    h1 = ev.solve_exact(build_instance("H1", 100, 4, 2, 0))
    assert ev.closed_share(h1) == pytest.approx(100 * 4 / 9)
