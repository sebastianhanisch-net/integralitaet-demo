"""Erzeugt und prüft die eingefrorenen Messtabellen ing_tables.json (jede Zahl der App und der README kommt aus diesen Zeilen).

Aufruf (Test-venv, OMP_NUM_THREADS=1, höchstens ein Rechenprozess zugleich):
  ing_make_tables.py --make raster,groesse,bloecke,teilproblem,suche [--tlim 30]   rechnet die Teile neu und schreibt sie in ing_tables.json (je Zelle ein Zwischenstand)
  ing_make_tables.py --check [--sample 7] [--full]                                 rechnet jede `sample`-te Zeile (n <= 40) und die Gegenbeispiele neu und vergleicht im Band; --full: auch die ganze Suche

Vorab festgelegte Kriterien: Modulkopf von ing_measure.py. Zufalls-Seeds: ing_constants.py (Raster 6 500 000+, Größenreihe 6 200 000+, Blöcke 6 400 000+, Teilproblem 6 300 000+, Suche 9 000 000+ und 9 800 000+).
Am Ende gibt der Lauf `GESAMT: <n> Prüfungen, <m> Fehler` aus."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ing_constants as C  # noqa: E402
import ing_measure as M  # noqa: E402
import ing_search as SEARCH  # noqa: E402

TABLE = ROOT / "ing_tables.json"
STATE = {"checks": 0, "errors": 0}


def count(checks, where=""):
    for text, ok in checks:
        STATE["checks"] += 1
        if not ok:
            STATE["errors"] += 1
            print("FEHLER:", text, where, flush=True)


def load():
    return json.loads(TABLE.read_text(encoding="utf-8")) if TABLE.exists() else {}


def save(data):
    TABLE.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def _round_row(row):
    return [round(v, 9) if isinstance(v, float) else v for v in row]


def make_raster(data, tlim):
    rows = []
    t0 = time.time()
    for m in C.RASTER_M:
        cell = 0
        for typ in C.RASTER_TYPES:
            for kappa in C.RASTER_KAPPA:
                cell += 1
                for rep in range(C.RASTER_REPS):
                    seed = C.RASTER_SEED_BASE + 10_000 * (100 * m + cell) + rep
                    row, checks = M.gap_row(typ, kappa, m, C.RASTER_N, rep, seed, tlim, second_ip=(rep % 5 == 0))
                    count(checks, f"raster {typ} {kappa} m={m} rep={rep}")
                    rows.append(_round_row(row))
                data["raster"] = dict(cols=list(M.GAP_COLS), rows=rows, complete=False, tlim=tlim)
                save(data)
                print(f"raster m={m} Typ {typ} Kapazität {kappa} % fertig, {len(rows)} Zeilen, {time.time() - t0:.0f} s", flush=True)
    data["raster"]["complete"] = True
    save(data)


def make_groesse(data, tlim):
    rows = []
    t0 = time.time()
    for m in C.SIZE_M:
        cell = 0
        for n in C.SIZE_N:
            for typ in C.SIZE_TYPES:
                for kappa in C.SIZE_KAPPA:
                    cell += 1
                    for rep in range(C.SIZE_REPS[m]):
                        seed = C.SIZE_SEED_BASE + 10_000 * (100 * m + cell) + rep
                        row, checks = M.gap_row(typ, kappa, m, n, rep, seed, tlim, second_ip=(rep % 5 == 0))
                        count(checks, f"groesse {typ} {kappa} m={m} n={n} rep={rep}")
                        rows.append(_round_row(row))
                    data["groesse"] = dict(cols=list(M.GAP_COLS), rows=rows, complete=False, tlim=tlim)
                    save(data)
                    print(f"groesse m={m} n={n} Typ {typ} Kapazität {kappa} % fertig, {len(rows)} Zeilen, {time.time() - t0:.0f} s", flush=True)
    data["groesse"]["complete"] = True
    save(data)


def make_bloecke(data):
    rows = []
    for n in C.BLOCK_N:
        for rep in range(C.BLOCK_REPS):
            row, checks = M.block_row(n, rep)
            count(checks, f"bloecke n={n} rep={rep}")
            rows.append(_round_row(row))
        print(f"bloecke n={n} fertig", flush=True)
    data["bloecke"] = dict(cols=list(M.BLOCK_COLS), rows=rows, complete=True)
    save(data)


def make_teilproblem(data):
    out = []
    for typ in ("C", "D"):
        res, checks = M.teilproblem_counts(typ)
        count(checks, f"teilproblem {typ}")
        out.append({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()})
        print("teilproblem", out[-1], flush=True)
    data["teilproblem"] = out
    save(data)


def make_suche(data):
    fam1, fam2, counter = [], [], []
    for (n, m) in SEARCH.FAMILY1_CONFIGS:
        res = _search_config(lambda k, n=n, m=m: SEARCH.tiny_family1(n, m, k), SEARCH.FAMILY1_PER_CONFIG, f"familie1 n={n} m={m}", counter)
        fam1.append(dict(n=n, m=m, **res))
        print("suche", fam1[-1], flush=True)
    for fi, (name, _, _) in enumerate(SEARCH.FAMILY2_SUBFAMILIES):
        for (n, m) in SEARCH.FAMILY2_CONFIGS:
            res = _search_config(lambda k, fi=fi, n=n, m=m: SEARCH.tiny_family2(fi, n, m, k), SEARCH.FAMILY2_PER_CONFIG, f"familie2 {name} n={n} m={m}", counter)
            fam2.append(dict(unterfamilie=name, n=n, m=m, **res))
            print("suche", fam2[-1], flush=True)
    data["suche"] = dict(familie1=fam1, familie2=fam2, gegenbeispiele=counter, complete=True)
    save(data)


def _search_config(make, per, label, counter):
    cnt = dict(instanzen=0, zulaessig=0, lp_luecke=0, dA_gt_lp=0, dA_eq_lp=0, dA_eq_ip=0)
    for k in range(per):
        seed, inst = make(k)
        cnt["instanzen"] += 1
        res = SEARCH.classify(inst)
        if res is None:
            continue
        cnt["zulaessig"] += 1
        count([("LP <= D_A <= IP und D_B = LP", res["ok"])], f"{label} k={k}")
        if res["gap"]:
            cnt["lp_luecke"] += 1
            if res["dA_gt_lp"]:
                cnt["dA_gt_lp"] += 1
            else:
                cnt["dA_eq_lp"] += 1
                counter.append(dict(familie=label, seed=seed, ip=res["ip"], lp=round(res["lp"], 6), dA=round(res["dA"], 6)))
        cnt["dA_eq_ip"] += int(res["dA_eq_ip"])
    return cnt


# ---------------------------------------------------------------------------------------------------------------------------------
def _close(x, y, rel=1e-6):
    if x is None or y is None:
        return x is None and y is None
    return abs(x - y) <= rel * (1.0 + abs(x))


def check(sample, full):
    data = load()
    for part in ("raster", "groesse"):
        t = data[part]
        count([(f"{part}: vollständig", t.get("complete") is True)])
        for idx, row in enumerate(t["rows"]):
            d = dict(zip(t["cols"], row))
            if idx % sample or d["n"] > 40 or d["state"] == "zeitlimit":
                continue
            new, checks = M.gap_row(d["typ"], d["kappa"], d["m"], d["n"], d["rep"], d["seed"], t["tlim"])
            count(checks, f"{part} Zeile {idx}")
            nd = dict(zip(t["cols"], new))
            count([(f"{part} Zeile {idx}: {k} im Band", nd[k] == d[k] if k in ("state", "leer") else _close(nd[k], d[k])) for k in ("state", "ip", "lp", "dA", "dB", "leer")], f"{part} Zeile {idx}")
    t = data["bloecke"]
    for idx, row in enumerate(t["rows"]):
        d = dict(zip(t["cols"], row))
        if idx % sample or d["n"] > 40:
            continue
        new, checks = M.block_row(d["n"], d["rep"])
        count(checks, f"bloecke Zeile {idx}")
        nd = dict(zip(t["cols"], new))
        count([(f"bloecke Zeile {idx}: {k} im Band", _close(nd[k], d[k])) for k in ("opt", "lp", "dual")] + [("nfrac gleich", nd["nfrac"] == d["nfrac"])])
    for rec in data["teilproblem"]:
        new, checks = M.teilproblem_counts(rec["typ"])
        count(checks, "teilproblem")
        count([(f"teilproblem {rec['typ']}: {k} gleich", new[k] == rec[k]) for k in ("rucksaecke", "a_lp_gt_int", "b_vectors", "b_nonintegral", "b_valuediff", "u_instances", "u_LA_gt_lp")])
    s = data["suche"]
    for g in s["gegenbeispiele"]:
        fam = g["familie"]
        for fi, (name, _, _) in enumerate(SEARCH.FAMILY2_SUBFAMILIES):
            if name in fam:
                n = int(fam.split("n=")[1].split()[0])
                m = int(fam.split("m=")[1].split()[0])
                k = g["seed"] - (9_800_000 + 100_000 * fi + 10_000 * n + 1_000 * m)
                _, inst = SEARCH.tiny_family2(fi, n, m, k)
                res = SEARCH.classify(inst)
                count([("Gegenbeispiel bleibt Gegenbeispiel (IP > LP, D_A = LP)", res["gap"] and not res["dA_gt_lp"] and res["ip"] == g["ip"])], f"seed {g['seed']}")
    if full:
        counter = []
        for rec in s["familie1"]:
            n, m = rec["n"], rec["m"]
            res = _search_config(lambda k, n=n, m=m: SEARCH.tiny_family1(n, m, k), SEARCH.FAMILY1_PER_CONFIG, f"familie1 n={n} m={m}", counter)
            count([(f"Suche Familie 1 n={n} m={m}: {k}", res[k] == rec[k]) for k in res])
        for rec in s["familie2"]:
            fi = [nm for nm, _, _ in SEARCH.FAMILY2_SUBFAMILIES].index(rec["unterfamilie"])
            n, m = rec["n"], rec["m"]
            res = _search_config(lambda k, fi=fi, n=n, m=m: SEARCH.tiny_family2(fi, n, m, k), SEARCH.FAMILY2_PER_CONFIG, f"familie2 {rec['unterfamilie']} n={n} m={m}", counter)
            count([(f"Suche Familie 2 {rec['unterfamilie']} n={n} m={m}: {k}", res[k] == rec[k]) for k in res])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make", help="Teile, kommagetrennt: raster, groesse, bloecke, teilproblem, suche")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sample", type=int, default=7)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--tlim", type=float, default=C.MILP_TABLE_LIMIT)
    args = ap.parse_args()
    if args.make:
        data = load()
        for part in args.make.split(","):
            part = part.strip()
            {"raster": lambda: make_raster(data, args.tlim), "groesse": lambda: make_groesse(data, args.tlim), "bloecke": lambda: make_bloecke(data),
             "teilproblem": lambda: make_teilproblem(data), "suche": lambda: make_suche(data)}[part]()
    elif args.check:
        check(args.sample, args.full)
    else:
        ap.print_help()
        return 2
    print(f"GESAMT: {STATE['checks']} Prüfungen, {STATE['errors']} Fehler")
    return 1 if STATE["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
