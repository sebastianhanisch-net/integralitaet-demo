"""Kennzahlen und Verdikte: die Werte LP, D_A, D_B, IP einer Instanz, die Subgradienten-Wege und alle Verdikt-Texte als reine Funktionen (Art, Text).

Jedes Verdikt bekommt Zahlen (nicht Zufalls-Seeds) und baut den Text aus ihnen; tests/test_verdicts.py prüft jede Schwelle und jede genannte Zahl an von Hand gesetzten Werten.
Zahlen im Text: deutsches Dezimalkomma, ganze Zahlen ohne Nachkommastellen. D_A = IP heißt hier „Dual-Wert gleich dem ganzzahligen Optimalwert“ (nicht: eine zulässige Lösung)."""

import math
from dataclasses import dataclass

import numpy as np

import ing_constants as C
import ing_dual as D
import ing_exact as E
import ing_subgrad as SG
from ing_scenario import Instance, build_instance

TOL = 1e-6
SELECTION_RATIO = 0.9  # bewiesene Instanzen je n: unter 90 % des größten Werts warnt das Verdikt vor ungleich besetzten Mitteln


def de(x: float, nd: int = 2) -> str:
    """Zahl mit deutschem Dezimalkomma; ganze Zahlen ohne Nachkommastellen, +∞ als „+∞“."""
    if x is None:
        return "–"
    if math.isinf(x):
        return "+∞" if x > 0 else "−∞"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",") + " %"


@dataclass(frozen=True)
class Settings:
    inst: str = C.DEFAULT_INSTANCE
    n: int = C.DEFAULT_N
    m: int = C.DEFAULT_M
    kappa: int = C.DEFAULT_KAPPA
    seed: int = C.DEFAULT_SEED


@dataclass(frozen=True)
class Exact:
    """Exakte Bezugswerte einer Instanz. dA = +inf bei leerer Hülle, dB = +inf bei unzulässiger LP; ip None bei unzulässigem oder unbewiesenem IP (ip_state sagt, was)."""

    lp: float | None
    dA: float
    dA_empty: bool
    dA_converged: bool
    dB: float
    ip: float | None
    ip_state: str


def solve_exact(inst: Instance, time_limit: float = C.MILP_LIVE_LIMIT) -> Exact:
    sol = E.lp_solution(inst)
    lp = None if sol is None else sol["value"]
    da = D.dual_A_cg(inst)
    db, _ = D.dual_B(inst)
    ip, state = E.ip_milp(inst, time_limit)
    return Exact(lp=lp, dA=da["D"], dA_empty=da["empty"], dA_converged=da["converged"], dB=db, ip=ip if state in ("optimal", "zeitlimit") else None, ip_state=state)


def settings_instance(s: Settings) -> Instance:
    return build_instance(s.inst, s.kappa, s.n, s.m, s.seed)


def closed_share(ex: Exact) -> float | None:
    """(D_A - LP) / (IP - LP) in Prozent; nur mit bewiesenem IP, endlichem D_A und LP-Lücke."""
    if ex.ip_state != "optimal" or ex.lp is None or ex.dA_empty or ex.ip - ex.lp <= TOL:
        return None
    return 100.0 * (ex.dA - ex.lp) / (ex.ip - ex.lp)


def run_paths(inst: Instance, ex: Exact, relax: str, evals: int) -> dict:
    """Subgradienten-Wege (Polyak-Schritt mit dem exakten Dual-Wert als Bezugswert) für A, B oder beide; Zähleinheit: Auswertungen von L."""
    out = {}
    if relax in ("A", "beide") and not ex.dA_empty and math.isfinite(ex.dA):
        out["A"] = SG.run_A(inst, ex.dA, evals)
    if relax in ("B", "beide") and math.isfinite(ex.dB):
        out["B"] = SG.run_B(inst, ex.dB, evals)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# Verdikte (Art, Text); Art = Streamlit-Methode (success, info, warning, error)
def verdict_prices(ex: Exact) -> tuple[str, str]:
    """Kernfrage: zwei Preise für dieselbe Aufgabe."""
    if ex.lp is None:
        return "warning", "Schon die LP-Relaxation ist unzulässig: die Kapazitäten reichen auch bei geteilter Zuordnung nicht (D_B = +∞); es gibt nichts zu vergleichen."
    if ex.ip_state == "unzulaessig":
        if ex.dA_empty:
            return "warning", (f"Kein ganzzahliger Plan existiert, die LP-Relaxation ist aber zulässig (LP = {de(ex.lp)}): die LP-Schranke merkt das nicht. "
                               "Das Dual der Zuordnung (A) ist +∞, weil die Hülle der zulässigen Mengen leer ist. Beobachtung in diesen Familien: eine leere Hülle zeigt Unzulässigkeit an, die Umkehrung ist nicht gezeigt.")
        return "warning", (f"Kein ganzzahliger Plan existiert, die LP ist zulässig (LP = {de(ex.lp)}). Hier ist die Hülle nicht leer (D_A = {de(ex.dA)}): das Dual merkt die Unzulässigkeit nicht.")
    if ex.ip_state != "optimal":
        return "warning", (f"Das ganzzahlige Optimum ist nicht bewiesen (Zeitgrenze oder unklarer Status). Bekannt sind LP = {de(ex.lp)}, D_A = {de(ex.dA)} und D_B = {de(ex.dB)}"
                           + (f"; beste gefundene Lösung {de(ex.ip)}." if ex.ip is not None else "."))
    gap = ex.ip - ex.lp
    dev_b = abs(ex.dB - ex.lp)
    if gap <= TOL:
        return "info", (f"Keine LP-Lücke: LP = Optimum = {de(ex.ip)}. Beide Duale enden dort (D_A = {de(ex.dA)}, D_B = {de(ex.dB)}); es gibt nichts zu schließen.")
    if ex.dA - ex.lp <= TOL:
        return "warning", (f"Kein Effekt: A bleibt bei der LP (D_A = {de(ex.dA)} = LP = {de(ex.lp)}), die LP-Lücke von {de(gap)} bleibt offen (Optimum {de(ex.ip)}). "
                           f"B endet ebenfalls bei der LP (Abweichung {de(dev_b, 2) if dev_b > 1e-9 else '0'}). "
                           "Das ist ein Beispiel dafür, dass „D_A größer als die LP“ nicht in jeder Instanz mit LP-Lücke gilt.")
    share = closed_share(ex)
    rounding = _rounding_text(ex)
    return "success", (f"B endet bei der LP (D_B = {de(ex.dB)}, LP = {de(ex.lp)}; das ist LP-Dualität). A liegt {de(ex.dA - ex.lp)} über der LP und schließt {pct(share)} der LP-Lücke "
                       f"((D_A − LP) ÷ (IP − LP) = {de(ex.dA - ex.lp)} ÷ {de(gap)}); das Optimum {de(ex.ip)} liegt {de(ex.ip - ex.dA)} über D_A. {rounding}")


def _rounding_text(ex: Exact) -> str:
    """Kosten sind ganzzahlig, daher darf jede untere Schranke aufgerundet werden; beides zeigen, weil die Rundung den Vergleich ändert."""
    ca = math.ceil(ex.dA - TOL)
    cl = math.ceil(ex.lp - TOL)
    return f"Kosten sind ganzzahlig, aufgerundet: ⌈LP⌉ = {de(cl)}, ⌈D_A⌉ = {de(ca)} ({'gleich' if ca == round(ex.ip) else 'ungleich'} dem Optimum {de(ex.ip)})."


def verdict_path(ex: Exact, paths: dict, evals: int) -> tuple[str, str]:
    """Experiment 1: wo die Subgradienten-Wege nach k Auswertungen stehen. Der Weg hängt auch von Schrittregel, Startpunkt und der jeweiligen Funktion ab; die exakten Werte sind die Aussage."""
    if not paths:
        return "info", "Kein Weg zu zeigen: der Dual-Wert ist nicht endlich (leere Hülle oder unzulässige LP)."
    parts = []
    if "A" in paths:
        p = paths["A"]
        parts.append(f"A: bestes L_A nach {len(p['L'])} Auswertungen {de(p['best'][-1])}, Abstand zu D_A ({de(ex.dA)}): {de(ex.dA - p['best'][-1])}")
    if "B" in paths:
        p = paths["B"]
        parts.append(f"B: bestes L_B nach {len(p['L'])} Auswertungen {de(p['best'][-1])}, Abstand zu D_B ({de(ex.dB)}): {de(ex.dB - p['best'][-1])}")
    return "info", (f"Weg des Subgradientenverfahrens (Polyak-Schritt mit dem exakten Dual-Wert als Bezugswert, höchstens {evals} Auswertungen von L; Start: billigste Zuordnung ohne Kapazität). "
                    + "; ".join(parts) + ". Der Abstand nach k Auswertungen hängt auch von Schrittregel, Startpunkt und der Form der jeweiligen Funktion ab; belastbar sind nur die exakten Werte D_A und D_B, nicht die Wege.")


def verdict_subproblem(rows: list[dict], b_nonintegral: int, b_total: int, b_valuediff: int) -> tuple[str, str]:
    """Experiment 2: Rucksack je Maschine (ganzzahlig gegen LP-Schranke) und Teilproblem B am gleichen Preisvektor. rows: je Maschine dict(machine, int, lpb)."""
    worst = max(rows, key=lambda r: r["lpb"] - r["int"])
    n_above = sum(1 for r in rows if r["lpb"] - r["int"] > 1e-9)
    kind = "success" if n_above else "info"
    if n_above:
        a_text = (f"Bei {n_above} von {len(rows)} Maschinen liegt die LP-Schranke des Rucksacks über dem ganzzahligen Wert (am stärksten Maschine {worst['machine']}: {de(worst['lpb'])} gegen {de(worst['int'])}, "
                  f"also {de(worst['lpb'] - worst['int'])} mehr): dem Rucksack fehlt die Ganzzahligkeitseigenschaft.")
    else:
        a_text = f"Bei diesen Preisen sind LP-Schranke und ganzzahliger Wert des Rucksacks bei allen {len(rows)} Maschinen gleich (ein Fall ohne Effekt für dieses Preisbild)."
    if b_total <= 0:
        b_text = "Teilproblem B: kein Preisvektor."
    elif b_nonintegral == 0 and b_valuediff == 0:
        b_text = "Teilproblem B (billigste Maschine je Auftrag): die LP-Ecke ist ganzzahlig und ihr Wert gleich dem ganzzahligen Minimum."
    else:
        b_text = f"Teilproblem B: LP-Ecke nicht ganzzahlig in {b_nonintegral} von {b_total}, Wert verschieden in {b_valuediff}."
    return kind, a_text + " " + b_text


def verdict_raster(st: dict, typ: str, kappa: int, m: int, n: int, exceptions: list[str], cells: int, rows_total: int) -> tuple[str, str]:
    """Experiment 3: Zählung einer Zelle (Typ, Kapazität, m) des Rasters und die Ausnahme-Zellen im selben Satz."""
    head = f"Typ {typ}, n = {n}, m = {m}, Kapazität {kappa} % der mittleren Last, {st['total']} Instanzen, davon {st['proven']} mit bewiesenem Optimum"
    notes = []
    if st["lp_infeasible"]:
        notes.append(f"{st['lp_infeasible']} mit unzulässiger LP")
    if st["ip_infeasible"]:
        notes.append(f"{st['ip_infeasible']} mit zulässiger LP, aber unzulässigem IP")
    if st["unproven"]:
        notes.append(f"{st['unproven']} nicht bewiesen (Zeitgrenze), ausgeschlossen")
    if notes:
        head += " (" + "; ".join(notes) + ")"
    if st["proven"] == 0:
        return "warning", head + ": nichts zu zählen."
    if st["lp_gap"] == 0:
        body = "in keiner Instanz gibt es eine LP-Lücke (Optimum = LP), also nichts zu schließen."
        kind = "info"
    else:
        body = (f"LP-Lücke in {st['lp_gap']} von {st['proven']}; D_A liegt über der LP in {st['dA_gt_lp']} von {st['lp_gap']}; D_A trifft das Optimum in {st['dA_eq_ip']} von {st['proven']} "
                f"(aufgerundet ⌈D_A⌉ = Optimum in {st['ceil_dA_eq_ip']}, ⌈LP⌉ = Optimum in {st['ceil_lp_eq_ip']}); geschlossener Anteil im Mittel {pct(st['share_mean'])}, "
                f"Median {pct(st['share_median'])}, kleinster {pct(st['share_min'])}.")
        kind = "success" if st["dA_gt_lp"] == st["lp_gap"] else "warning"
    if exceptions:
        ex_text = f" Ausnahme im Raster ({cells} Zellen, {rows_total} Instanzen): " + "; ".join(exceptions) + "."
    else:
        ex_text = f" Im ganzen Raster ({cells} Zellen, {rows_total} Instanzen) gibt es keine Instanz mit LP-Lücke und D_A = LP."
    return kind, head + ": " + body + ex_text + " Beobachtung dieses Rasters, kein Satz."


def raster_exceptions(cells: dict) -> list[str]:
    """Zellen, in denen es Instanzen mit LP-Lücke gibt, aber D_A nicht über der LP liegt. cells: {Bezeichnung: gap_stats}."""
    out = []
    for name, st in cells.items():
        if st["lp_gap"] and st["dA_gt_lp"] < st["lp_gap"]:
            out.append(f"{name}: D_A > LP nur in {st['dA_gt_lp']} von {st['lp_gap']}")
    return out


def verdict_size(series: list[dict], label: str) -> tuple[str, str]:
    """Experiment 4 (GAP): beide relativen Lücken und der geschlossene Anteil über n. series: je n ein dict(n, st = gap_stats)."""
    from ing_tables import steps_down

    usable = [s for s in series if s["st"]["proven"] > 0]
    if len(usable) < 2:
        return "warning", f"{label}: zu wenige bewiesene Instanzen für einen Vergleich über n."
    first, last = usable[0], usable[-1]
    f, l_ = first["st"], last["st"]
    lp_down, steps = steps_down([s["st"]["rel_lp_gap"] for s in usable])
    lag_down, _ = steps_down([s["st"]["rel_lag_gap"] for s in usable])
    share_down, share_steps = steps_down([s["st"]["share_mean"] for s in usable])
    text = (f"{label}: von n = {first['n']} ({f['proven']} bewiesene Instanzen) bis n = {last['n']} ({l_['proven']}) fällt die relative LP-Lücke von {pct(f['rel_lp_gap'], 3)} auf {pct(l_['rel_lp_gap'], 3)} "
            f"(in {lp_down} von {steps} Schritten) und die relative Lagrange-Lücke von {pct(f['rel_lag_gap'], 3)} auf {pct(l_['rel_lag_gap'], 3)} (in {lag_down} von {steps} Schritten). "
            f"Die absolute Lagrange-Lücke (Optimum − D_A) liegt zwischen {de(min(s['st']['abs_lag_gap'] for s in usable))} und {de(max(s['st']['abs_lag_gap'] for s in usable))} Kosteneinheiten. ")
    if f["share_mean"] is not None and l_["share_mean"] is not None:
        text += (f"Der geschlossene Anteil der LP-Lücke geht von {pct(f['share_mean'])} auf {pct(l_['share_mean'])} und sinkt in {share_down} von {share_steps} Schritten; "
                 f"D_A trifft das Optimum bei n = {last['n']} in {l_['dA_eq_ip']} von {l_['proven']} Instanzen (bei n = {first['n']}: {f['dA_eq_ip']} von {f['proven']}). ")
    unproven = sum(s["st"]["unproven"] for s in series)
    kind = "info"
    if unproven:
        text += f"Nicht bewiesen (Zeitgrenze) und in keinem Mittel enthalten: {unproven} Instanz(en). "
    counts = [s["st"]["proven"] + s["st"].get("ip_infeasible", 0) for s in usable]  # entschieden = bewiesen oder bewiesen unzulässig; nur Unbewiesenes verzerrt die Auswahl
    if min(counts) < SELECTION_RATIO * max(counts):
        kind = "warning"
        text += (f"Achtung: Die Zahl bewiesener Instanzen schwankt mit n zwischen {min(counts)} und {max(counts)}; unbewiesen bleiben die schweren Instanzen (hier vor allem Typ D). "
                 "Die Mittel über n sind dann nicht über gleich besetzte Mengen gebildet und nur bedingt vergleichbar. ")
    text += "Beobachtung dieser Familie bei festem m und fester Kapazität, keine Erklärung."
    return kind, text


def verdict_blocks(series: list[dict]) -> tuple[str, str]:
    """Experiment 4 (Gegenfall Blöcke). series: je Blockzahl dict(n, st = block_stats)."""
    first, last = series[0], series[-1]
    f, l_ = first["st"], last["st"]
    lp_vals = [s["st"]["rel_lp_gap"] for s in series]
    return "info", (f"Zweite, andere Familie (Blöcke mit zwei Kopplungen, Maximierung): von n = {first['n']} bis n = {last['n']} Blöcken bleibt die relative LP-Lücke zwischen {pct(min(lp_vals), 2)} und {pct(max(lp_vals), 2)}, "
                    f"die relative Lagrange-Lücke fällt von {pct(f['rel_lag_gap'], 3)} auf {pct(l_['rel_lag_gap'], 3)}, der geschlossene Anteil steigt von {pct(f['share_mean'])} auf {pct(l_['share_mean'])}. "
                    f"Im Dual-Optimum sind höchstens {max(s['st']['max_nfrac'] for s in series)} Blöcke gebrochen (Zahl der Kopplungen: 2). Bei GAP sinkt dieser Anteil, hier steigt er: beides sind Beobachtungen dieser Familien.")


def verdict_false_claim(size_gap: int, size_gt: int, tiny_gap: int, tiny_gt: int, counterexamples: int) -> tuple[str, str]:
    """Experiment 5: „D_A ist in jeder Instanz mit LP-Lücke größer als die LP“ ist eine Beobachtung dieser Familien, kein Satz."""
    return "warning", (f"In den GAP-Tabellen dieser Demo (Größenreihe und Raster) gilt D_A > LP in {size_gt} von {size_gap} Instanzen mit LP-Lücke, in den winzigen Familien in {tiny_gt} von {tiny_gap}; "
                       f"{counterexamples} Instanz(en) der winzigen Familien zeigen D_A = LP bei LP-Lücke (G2). Die winzigen Familien wurden nacheinander gewählt, bis ein Gegenbeispiel auftrat: "
                       "das ist keine Seltenheitsaussage. Beobachtung dieser Familien, kein Satz; ein Gegenbeispiel genügt.")


def verdict_infeasible(ex: Exact, typ: str, seed: int) -> tuple[str, str]:
    """Experiment 6: eine kleine Instanz, an der man die Unzulässigkeit erkennen kann (oder nicht)."""
    if ex.lp is None:
        return "info", f"Typ {typ}, Zufalls-Seed {seed}: schon die LP ist unzulässig (D_B = +∞)."
    if ex.ip_state == "unzulaessig":
        return verdict_prices(ex)
    if ex.ip_state != "optimal":
        return "warning", f"Typ {typ}, Zufalls-Seed {seed}: Optimum nicht bewiesen."
    return "info", (f"Typ {typ}, Zufalls-Seed {seed}: zulässige Instanz (Optimum {de(ex.ip)}, LP {de(ex.lp)}, D_A {de(ex.dA)}). Suchen Sie mit dem Knopf eine Instanz ohne ganzzahligen Plan.")


# ---------------------------------------------------------------------------------------------------------------------------------
def subproblem_values(inst: Instance, lam, machine_filter=None) -> list[dict]:
    """Je Maschine: ganzzahliger Rucksack-Wert und LP-Schranke bei Preisen lam (Gewinn v_j = lam_j - c_ij)."""
    from ing_knapsack import knap_lp_bound, knap_max

    c, a, b = inst.arrays()
    lam = np.asarray(lam, dtype=float)
    rows = []
    for i in range(inst.m):
        v = lam - c[i]
        val, x = knap_max(v, a[i], int(b[i]))
        rows.append(dict(machine=i + 1, int=val, lpb=knap_lp_bound(v, a[i], int(b[i])), chosen=[int(j) + 1 for j in np.flatnonzero(x)]))
    return rows


def subproblem_B(inst: Instance, mu) -> dict:
    """Teilproblem B am Preisvektor mu: LP über alle Aufträge (Simplex-Ecke) gegen das ganzzahlige Minimum je Auftrag."""
    from scipy.optimize import linprog

    c, a, b = inst.arrays()
    m, n = c.shape
    mu = np.asarray(mu, dtype=float)
    cost = c + mu[:, None] * a
    aeq = np.zeros((n, m * n))
    for j in range(n):
        for i in range(m):
            aeq[j, i * n + j] = 1.0
    res = linprog(cost.reshape(-1).astype(float), A_eq=aeq, b_eq=np.ones(n), bounds=(0, 1), method="highs-ds")
    x = res.x
    integral = bool(np.all(np.minimum(np.abs(x), np.abs(x - 1)) < 1e-9))
    int_val = float(cost.min(axis=0).sum())
    return dict(lp_value=float(res.fun), int_value=int_val, integral=integral, equal=abs(res.fun - int_val) <= 1e-7)
