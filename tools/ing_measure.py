"""Messzeilen der eingefrorenen Tabellen (ing_tables.json): je Instanz eine Zeile, jede Zeile mit eigenen Prüfungen. Gebraucht von tools/ing_make_tables.py und den Tests.

Vorab festgelegt (vor dem Lauf, in diesem Modulkopf):
* Zähleinheit: Instanzen. „bewiesen“ = milp mit mip_rel_gap = 0, Status 0, Zeitgrenze nicht erreicht; unbewiesene Instanzen werden gezählt und aus allen Lücken-Mitteln ausgeschlossen.
* LP-Lücke = IP - LP > 1e-6; D_A > LP heißt D_A - LP > 1e-6; D_A = IP heißt |D_A - IP| <= 1e-6; aufgerundet heißt ceil(Wert - 1e-6).
* Geschlossener Anteil = (D_A - LP) / (IP - LP), nur Instanzen mit LP-Lücke; relative Lücke = (IP - Schranke) / IP.
* Prüfungen je Zeile: D_B = LP (1e-6 relativ); Spaltengenerierung konvergiert und beste Auswertung L = D_A (1e-5 relativ); LP <= D_A <= IP (1e-6); unabhängiger Rucksack (milp) an
  lambda_best gibt dieselbe Auswertung L; n <= 12: Aufzählung = Spaltengenerierung; leere Hülle nur bei unzulässigem IP; alle fünf Instanzen (n <= 40) zweiter Beweis des IP per CP-SAT.
Es gibt keinen abgestimmten Parameter, der D_A ändert (die Glättung ändert nur den Weg, geprüft gegen Aufzählung und Multiplikatorraum in tests/)."""

# ruff: noqa: E402
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from ing_blocks import make_blocks, solve_blocks
from ing_dual import dual_A_cg, dual_B, lagrange_A
from ing_enum import dual_A_enum
from ing_exact import ip_milp, lp_bound, lp_solution
from ing_knapsack import knap_lp_bound, knap_max
from ing_rng import SplitMix64
from ing_scenario import make_instance

GAP_COLS = ("typ", "kappa", "m", "n", "rep", "seed", "state", "ip", "lp", "dA", "dB", "leer")
BLOCK_COLS = ("n", "rep", "seed", "state", "opt", "lp", "dual", "nfrac")


def _rel(x):
    return 1e-6 * (1.0 + abs(x))


def _knap_milp(v, w, cap):
    n = len(v)
    res = milp(-np.asarray(v, dtype=float), constraints=[LinearConstraint(np.asarray(w, dtype=float)[None, :], -np.inf, float(cap))],
               integrality=np.ones(n), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})
    if res.status != 0:
        raise RuntimeError("Rucksack-milp nicht gelöst")
    return float(-res.fun)


def cpsat_opt(inst, time_limit=30.0):
    """Zweiter Beweis des ganzzahligen Optimums mit CP-SAT (nur Prüfung, nicht in der App). Gibt (Wert oder None, 'optimal'|'unzulaessig'|'zeitlimit')."""
    from ortools.sat.python import cp_model

    c, a, b = inst.c, inst.a, inst.b
    m, n = inst.m, inst.n
    md = cp_model.CpModel()
    x = [[md.NewBoolVar("") for _ in range(n)] for _ in range(m)]
    for j in range(n):
        md.AddExactlyOne(x[i][j] for i in range(m))
    for i in range(m):
        md.Add(sum(int(a[i][j]) * x[i][j] for j in range(n)) <= int(b[i]))
    md.Minimize(sum(int(c[i][j]) * x[i][j] for i in range(m) for j in range(n)))
    sv = cp_model.CpSolver()
    sv.parameters.num_search_workers = 1
    sv.parameters.max_time_in_seconds = float(time_limit)
    st = sv.Solve(md)
    if st == cp_model.INFEASIBLE:
        return None, "unzulaessig"
    if st == cp_model.OPTIMAL:
        return float(sv.ObjectiveValue()), "optimal"
    return None, "zeitlimit"


def gap_row(typ, kappa, m, n, rep, seed, tlim=30.0, second_ip=False):
    """Eine Instanz der GAP-Familie: gibt (Zeile, Liste der Prüfungen [(Text, bestanden)])."""
    inst = make_instance(typ, kappa, n, m, seed)
    checks = []
    lp = lp_bound(inst)
    if lp is None:
        return [typ, kappa, m, n, rep, seed, "lp-unzulaessig", None, None, None, None, 0], checks
    da = dual_A_cg(inst)
    ip, state = ip_milp(inst, tlim)
    db, _ = dual_B(inst)
    checks.append(("D_B = LP", abs(db - lp) <= _rel(lp)))
    checks.append(("Spaltengenerierung beendet", da["converged"]))
    if da["empty"]:
        checks.append(("leere Hülle nur bei unzulässigem IP", state == "unzulaessig"))
        dval = None
    else:
        dval = da["D"]
        checks.append(("beste Auswertung L = D_A", abs(da["best_L"] - dval) <= 1e-5 * (1.0 + abs(dval))))
        checks.append(("LP <= D_A", dval >= lp - _rel(lp)))
        c, a, b = inst.arrays()
        lam = da["lam_best"]
        lm = float(lam.sum()) - sum(_knap_milp(lam - c[i], a[i], int(b[i])) for i in range(m))
        checks.append(("Rucksack milp = Rucksack DP an lambda_best", abs(lm - da["best_L"]) <= _rel(lm)))
        v_dp, _ = lagrange_A(inst, lam)
        checks.append(("Rucksack DP deterministisch", abs(v_dp - da["best_L"]) <= 1e-9 * (1 + abs(v_dp))))
        if state == "optimal":
            checks.append(("D_A <= IP", dval <= ip + _rel(ip)))
        if n <= 12:
            de = dual_A_enum(inst)
            checks.append(("Aufzählung = Spaltengenerierung", de is not None and abs(de - dval) <= 1e-5))
    if second_ip and n <= 40 and state in ("optimal", "unzulaessig"):
        ip2, st2 = cpsat_opt(inst)
        if st2 != "zeitlimit":
            checks.append(("IP: milp = CP-SAT", st2 == state and (ip is None or abs(ip2 - ip) <= 1e-6)))
    return [typ, kappa, m, n, rep, seed, state, ip, lp, dval, db, int(da["empty"])], checks


def block_row(n, rep):
    """Eine Instanz der Blockfamilie (Maximierung): gibt (Zeile, Prüfungen)."""
    seed = 6_400_000 + 1000 * n + rep
    p, w, u, cap, bound = make_blocks(n, seed)
    res = solve_blocks(p, w, u, cap, bound)
    checks = [("Optimum <= Dual <= LP", res["opt"] - 1e-6 <= res["dual"] <= res["lp"] + 1e-6 and res["state"] == "optimal"),
              ("höchstens so viele gebrochene Blöcke wie Kopplungen", res["nfrac"] <= 2)]
    return [n, rep, seed, res["state"], res["opt"], res["lp"], res["dual"], res["nfrac"]], checks


def teilproblem_counts(typ, instances=20, vectors=25, n=20, m=3, kappa=90, base_seed=6_300_000):
    """Rucksack-Teilproblem (A) und Teilproblem B an zufälligen Preisvektoren sowie an den Preisen u* der LP.

    Zähleinheit: Rucksäcke (Instanz x Preisvektor x Maschine) bzw. Preisvektoren. Zufallspreise lambda_j = mittlere Kosten * (0,4 bis 1,6); mu_i gleichverteilt auf 0..3.
    Gibt dict mit den Zählungen und den Prüfungen."""
    from scipy.optimize import linprog  # Teilproblem B als LP über alle Aufträge (Simplex liefert Ecken)

    n_a = n_adiff = 0
    rel = []
    n_b = n_bfrac = n_bdiff = 0
    n_inst_u = n_u_gt = n_u_lpeq = 0
    checks = []
    for rep in range(instances):
        seed = base_seed + (0 if typ == "C" else 1000) + rep
        inst = make_instance(typ, kappa, n, m, seed)
        c, a, b = inst.arrays()
        rr = SplitMix64(seed * 13 + 7)
        cm = float(c.mean())
        for _ in range(vectors):
            lam = np.array([cm * (0.4 + 1.2 * rr.random()) for _ in range(n)])
            for i in range(m):
                v = lam - c[i]
                dp, _ = knap_max(v, a[i], int(b[i]))
                ub = knap_lp_bound(v, a[i], int(b[i]))
                checks.append(("LP-Schranke >= ganzzahliger Wert", ub >= dp - 1e-9))
                n_a += 1
                if ub - dp > 1e-9:
                    n_adiff += 1
                    rel.append((ub - dp) / max(1e-12, dp))
            mu = np.array([3.0 * rr.random() for _ in range(m)])
            cost = c + mu[:, None] * a
            aeq = np.zeros((n, m * n))
            for j in range(n):
                for i in range(m):
                    aeq[j, i * n + j] = 1.0
            lpr = linprog(cost.reshape(-1), A_eq=aeq, b_eq=np.ones(n), bounds=(0, 1), method="highs-ds")
            xv = lpr.x
            integral = bool(np.all(np.minimum(np.abs(xv), np.abs(xv - 1)) < 1e-9))
            n_b += 1
            if not integral:
                n_bfrac += 1
            if abs(lpr.fun - float(cost.min(axis=0).sum())) > 1e-7:
                n_bdiff += 1
        # Preise u* der LP: L_A(u*) gegen die LP und gegen den Rucksack mit LP-Relaxation
        sol = lp_solution(inst)
        if sol is not None:
            n_inst_u += 1
            lam_u = sol["u"]
            val, _ = lagrange_A(inst, lam_u)
            lp_relaxed = float(lam_u.sum()) - sum(knap_lp_bound(lam_u - c[i], a[i], int(b[i])) for i in range(m))
            checks.append(("L_A(u*) >= LP", val >= sol["value"] - _rel(sol["value"])))
            checks.append(("Dual mit LP-Rucksack bei u* = LP", abs(lp_relaxed - sol["value"]) <= _rel(sol["value"])))
            n_u_lpeq += int(abs(lp_relaxed - sol["value"]) <= _rel(sol["value"]))
            n_u_gt += int(val - sol["value"] > 1e-6)
    return dict(typ=typ, n=n, m=m, kappa=kappa, instances=instances, vectors=vectors, rucksaecke=n_a, a_lp_gt_int=n_adiff,
                a_rel_mean=float(np.mean(rel)) if rel else 0.0, a_rel_max=float(np.max(rel)) if rel else 0.0,
                b_vectors=n_b, b_nonintegral=n_bfrac, b_valuediff=n_bdiff,
                u_instances=n_inst_u, u_LA_gt_lp=n_u_gt, u_relaxed_eq_lp=n_u_lpeq), checks
