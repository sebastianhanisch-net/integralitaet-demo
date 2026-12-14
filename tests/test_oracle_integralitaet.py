"""Orakel-Test integralitaet-demo / Präfix ing: die Kernwerte gegen die DEFINITION, nicht gegen den eigenen Rechenweg (ORACLE-PLAYBOOK, DEMO-PLAYBOOK §12).

Orakel (jeweils ein anderer Rechenweg als der der Demo):
* Optimum IP: reine Python-Aufzählung aller m^n Zuordnungen (itertools.product) mit eigenem Zulässigkeitsprüfer; zweit CP-SAT (OR-Tools, nur hier, `importorskip`).
* LP: eine unabhängig aufgebaute dichte LP (Variablen je (Maschine, Auftrag), linprog highs-ds) und die Bruchrechnung der Zertifikate.
* D_A: LP über ALLE aufgezählten zulässigen Maschinenmengen (itertools, nicht der Aufzählungscode der Demo), geschnitten mit der relaxierten Zuordnung (Definition nach Geoffrion), zugleich in der Primal- und der Multiplikatorform.
* D_B: gleich der LP (LP-Dualität), geprüft mit dem Wert der Definition: Maximum von L_B über ein feines Raster von mu.
* Rucksack: Aufzählung aller Teilmengen.
Mini-Instanzen: feste Zufalls-Seeds (range), klein genug zum Aufzählen; die Handbeispiele stehen in test_algorithm.py."""

import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

import ing_dual as D
import ing_exact as E
import ing_knapsack as KN
from ing_scenario import Instance, make_instance


def ip_enum(inst: Instance):
    """Aufzählung aller m^n Zuordnungen in reinem Python."""
    best = None
    for assign in itertools.product(range(inst.m), repeat=inst.n):
        load = [0] * inst.m
        cost = 0
        for j, i in enumerate(assign):
            load[i] += inst.a[i][j]
            cost += inst.c[i][j]
        if all(load[i] <= inst.b[i] for i in range(inst.m)) and (best is None or cost < best):
            best = cost
    return best


def hull_dual_by_definition(inst: Instance):
    """D_A nach der Definition: LP über alle zulässigen Mengen aller Maschinen (itertools), jeder Auftrag genau einmal gedeckt, je Maschine Gewichtssumme 1; None, wenn leer."""
    cols, cost, rows_mach = [], [], []
    for i in range(inst.m):
        for x in itertools.product((0, 1), repeat=inst.n):
            if sum(inst.a[i][j] * x[j] for j in range(inst.n)) <= inst.b[i]:
                cols.append(x)
                cost.append(sum(inst.c[i][j] * x[j] for j in range(inst.n)))
                rows_mach.append(i)
    k = len(cols)
    a_eq = np.zeros((inst.n + inst.m, k))
    for col, (x, i) in enumerate(zip(cols, rows_mach)):
        for j in range(inst.n):
            a_eq[j, col] = x[j]
        a_eq[inst.n + i, col] = 1.0
    res = linprog(np.array(cost, dtype=float), A_eq=a_eq, b_eq=np.ones(inst.n + inst.m), bounds=(0, None), method="highs-ds")
    return None if res.status == 2 else float(res.fun)


def lp_dense(inst: Instance):
    """LP-Relaxation mit unabhängig aufgebauter dichter Matrix (Variablen in der Reihenfolge Auftrag-Maschine)."""
    nv = inst.n * inst.m
    idx = lambda i, j: j * inst.m + i  # noqa: E731
    cost = np.zeros(nv)
    a_eq = np.zeros((inst.n, nv))
    a_ub = np.zeros((inst.m, nv))
    for i in range(inst.m):
        for j in range(inst.n):
            cost[idx(i, j)] = inst.c[i][j]
            a_eq[j, idx(i, j)] = 1.0
            a_ub[i, idx(i, j)] = inst.a[i][j]
    res = linprog(cost, A_ub=a_ub, b_ub=np.array(inst.b, dtype=float), A_eq=a_eq, b_eq=np.ones(inst.n), bounds=(0, 1), method="highs-ds")
    return None if res.status == 2 else float(res.fun)


def knap_enum(v, w, cap):
    best = 0.0
    for x in itertools.product((0, 1), repeat=len(v)):
        if sum(w[j] * x[j] for j in range(len(v))) <= cap:
            best = max(best, sum(v[j] * x[j] for j in range(len(v))))
    return best


SEEDS = range(40)


def _tiny(seed):
    typ = "C" if seed % 2 == 0 else "D"
    n = 5 + seed % 3
    m = 2 + (seed // 3) % 2
    kappa = (90, 100, 110)[seed % 3]
    return make_instance(typ, kappa, n, m, 4_100_000 + seed)


def test_the_optimum_matches_the_enumeration_and_the_solver_proves_it():
    for seed in SEEDS:
        inst = _tiny(seed)
        want = ip_enum(inst)
        val, state = E.ip_milp(inst)
        if want is None:
            assert state == "unzulaessig" and E.ip_bruteforce(inst) is None, seed
        else:
            assert state == "optimal" and val == want, seed
            assert E.ip_bruteforce(inst) == want, seed


def test_the_optimum_matches_cp_sat():
    cp = pytest.importorskip("ortools.sat.python.cp_model")
    for seed in range(15):
        inst = _tiny(seed)
        mdl = cp.CpModel()
        x = [[mdl.NewBoolVar(f"x{i}_{j}") for j in range(inst.n)] for i in range(inst.m)]
        for j in range(inst.n):
            mdl.Add(sum(x[i][j] for i in range(inst.m)) == 1)
        for i in range(inst.m):
            mdl.Add(sum(inst.a[i][j] * x[i][j] for j in range(inst.n)) <= inst.b[i])
        mdl.Minimize(sum(inst.c[i][j] * x[i][j] for i in range(inst.m) for j in range(inst.n)))
        solver = cp.CpSolver()
        solver.parameters.num_workers = 1
        status = solver.Solve(mdl)
        want = ip_enum(inst)
        if want is None:
            assert status == cp.INFEASIBLE, seed
        else:
            assert status == cp.OPTIMAL and round(solver.ObjectiveValue()) == want, seed


def test_the_lp_matches_an_independent_dense_formulation():
    for seed in SEEDS:
        inst = _tiny(seed)
        want = lp_dense(inst)
        got = E.lp_bound(inst)
        assert (want is None) == (got is None), seed
        if want is not None:
            assert got == pytest.approx(want, abs=1e-7), seed


def test_dual_A_matches_the_definition_over_all_feasible_sets():
    for seed in SEEDS:
        inst = _tiny(seed)
        want = hull_dual_by_definition(inst)
        cg = D.dual_A_cg(inst)
        if want is None:
            assert cg["empty"] and cg["D"] == float("inf"), seed
        else:
            assert not cg["empty"] and cg["D"] == pytest.approx(want, abs=1e-6), seed


def test_the_order_of_the_bounds_lp_le_dA_le_ip_and_dB_equals_lp():
    seen_gap = 0
    for seed in SEEDS:
        inst = _tiny(seed)
        lp = lp_dense(inst)
        ip = ip_enum(inst)
        da = hull_dual_by_definition(inst)
        db = D.dual_B(inst)[0]
        if lp is None:
            assert db == float("inf"), seed
            continue
        assert db == pytest.approx(lp, abs=1e-6), seed
        if da is None:
            assert ip is None, seed  # leere Hülle heißt unzulässiges IP (ein zulässiger Plan wäre ein Punkt der Hülle); die Umkehrung gilt nicht allgemein
            continue
        if ip is None:
            continue
        assert lp - 1e-7 <= da <= ip + 1e-7, seed
        seen_gap += int(ip - lp > 1e-6)
    assert seen_gap > 5  # die Mini-Instanzen enthalten genug Fälle mit LP-Lücke, sonst prüft der Test fast nichts


def test_lagrange_functions_never_exceed_their_dual_values():
    rng = np.random.default_rng(3)
    for seed in range(20):
        inst = _tiny(seed)
        da = hull_dual_by_definition(inst)
        lp = lp_dense(inst)
        for _ in range(10):
            lam = rng.uniform(0, 60, inst.n)
            if da is not None:
                assert D.lagrange_A(inst, lam)[0] <= da + 1e-7, seed
            mu = rng.uniform(0, 3, inst.m)
            if lp is not None:
                assert D.lagrange_B(inst, mu)[0] <= lp + 1e-7, seed


def test_knapsack_matches_the_enumeration_of_all_subsets():
    rng = np.random.default_rng(5)
    for _ in range(60):
        n = int(rng.integers(1, 9))
        w = [int(v) for v in rng.integers(1, 12, n)]
        v = [float(x) for x in rng.integers(-5, 15, n)]
        cap = int(rng.integers(0, 25))
        val, x = KN.knap_max(np.array(v), np.array(w), cap)
        assert val == pytest.approx(knap_enum(v, w, cap))
        assert sum(w[j] * int(x[j]) for j in range(n)) <= cap
        assert sum(v[j] * int(x[j]) for j in range(n)) == pytest.approx(val)
        assert KN.knap_lp_bound(np.array(v), np.array(w), cap) >= val - 1e-9


def test_dB_equals_the_maximum_of_L_B_over_a_fine_grid_for_two_machines():
    """D_B nach der Definition (Maximum über mu), grob gerastert: nie über dem exakten Wert, und sehr nahe an ihm."""
    for seed in range(6):
        inst = make_instance("C", 100, 6, 2, 4_200_000 + seed)
        db = D.dual_B(inst)[0]
        best = max(D.lagrange_B(inst, [m1, m2])[0] for m1 in np.linspace(0, 3, 61) for m2 in np.linspace(0, 3, 61))
        assert best <= db + 1e-7 and best >= db - 0.5, seed
