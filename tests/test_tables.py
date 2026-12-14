"""Eingefrorene Tabellen (ing_tables.json): Vollständigkeit, Invarianten über ALLE Zeilen, Stichprobe neu gerechnet (in Bändern, nie auf Laufzeit oder letzte Binärstelle).

Der Erzeuger `tools/ing_make_tables.py --check` rechnet jede siebte Zeile neu; hier ein kleiner Teil davon, damit die Suite ihn mit abdeckt."""

import pytest

import ing_constants as C
import ing_dual as D
import ing_exact as E
import ing_tables as T
from ing_scenario import make_instance

TABLES = T.load_tables()
RASTER = T.part_rows("raster", TABLES)
SIZE = T.part_rows("groesse", TABLES)
BLOCKS = T.part_rows("bloecke", TABLES)


def test_tables_are_complete_and_have_the_documented_size():
    assert TABLES["raster"]["complete"] is True and TABLES["groesse"]["complete"] is True and TABLES["suche"]["complete"] is True
    assert len(RASTER) == len(C.RASTER_M) * len(C.RASTER_TYPES) * len(C.RASTER_KAPPA) * C.RASTER_REPS
    cells = len(C.SIZE_N) * len(C.SIZE_TYPES) * len(C.SIZE_KAPPA)
    assert len(SIZE) == cells * sum(C.SIZE_REPS[m] for m in C.SIZE_M)
    assert len(BLOCKS) == len(C.BLOCK_N) * C.BLOCK_REPS


def test_every_cell_of_the_grids_has_its_full_number_of_instances():
    for m in C.RASTER_M:
        for typ in C.RASTER_TYPES:
            for kappa in C.RASTER_KAPPA:
                assert len(T.select(RASTER, m=m, typ=typ, kappa=kappa)) == C.RASTER_REPS
    for n in C.SIZE_N:
        for m in C.SIZE_M:
            for typ in C.SIZE_TYPES:
                for kappa in C.SIZE_KAPPA:
                    assert len(T.select(SIZE, n=n, m=m, typ=typ, kappa=kappa)) == C.SIZE_REPS[m]


def test_seeds_are_unique_within_each_part():
    for rows in (RASTER, SIZE):
        seeds = [r["seed"] for r in rows]
        assert len(seeds) == len(set(seeds))


def test_invariants_hold_in_every_row():
    for r in RASTER + SIZE:
        if r["state"] == "lp-unzulaessig":
            assert r["lp"] is None and r["dA"] is None
            continue
        assert abs(r["dB"] - r["lp"]) <= 1e-6 * (1 + abs(r["lp"])), r  # D_B = LP (LP-Dualität)
        if r["leer"]:
            assert r["dA"] is None and r["state"] == "unzulaessig", r  # leere Hülle nur bei unzulässigem IP (Umkehrung nicht behauptet)
            continue
        assert r["dA"] >= r["lp"] - 1e-6 * (1 + abs(r["lp"])), r
        if r["state"] == "optimal":
            assert r["dA"] <= r["ip"] + 1e-6 * (1 + abs(r["ip"])), r
            assert r["lp"] <= r["ip"] + 1e-6 * (1 + abs(r["ip"])), r
            assert abs(r["ip"] - round(r["ip"])) < 1e-9, r  # ganzzahlige Kosten


def test_block_rows_satisfy_the_order_and_the_fractional_block_bound():
    for r in BLOCKS:
        assert r["state"] == "optimal"
        assert r["opt"] - 1e-6 <= r["dual"] <= r["lp"] + 1e-6
        assert r["nfrac"] <= 2  # höchstens so viele gebrochene Blöcke wie Kopplungen (Beobachtung dieser Familie, belegt am Dual-Optimum)


def test_unproven_instances_are_counted_separately_and_never_as_optimal():
    for rows in (RASTER, SIZE):
        st = T.gap_stats(rows)
        assert st["proven"] + st["unproven"] + st["ip_infeasible"] + st["lp_infeasible"] == st["total"]
    assert T.gap_stats(RASTER)["unproven"] == 0
    # unbewiesen (Zeitgrenze 30 s) sind nur große Instanzen; die Verdikte warnen, wenn die Besetzung je n schwankt
    assert all(r["n"] >= 40 for r in SIZE if r["state"] in ("zeitlimit", "unklar"))
    assert all(r["ip"] is None or r["state"] != "optimal" or float(r["ip"]).is_integer() for r in SIZE)


def _sample(rows, k, stride):
    return [r for r in rows if r["n"] <= 20][::stride][:k]


@pytest.mark.parametrize("part", ["raster", "groesse"])
def test_a_sample_of_rows_recomputes_in_bands(part):
    rows = RASTER if part == "raster" else SIZE
    for r in _sample(rows, 6, 53):
        inst = make_instance(r["typ"], r["kappa"], r["n"], r["m"], r["seed"])
        lp = E.lp_bound(inst)
        if r["state"] == "lp-unzulaessig":
            assert lp is None
            continue
        assert lp == pytest.approx(r["lp"], abs=1e-6)
        assert D.dual_B(inst)[0] == pytest.approx(r["dB"], abs=1e-5)
        cg = D.dual_A_cg(inst)
        assert cg["empty"] == bool(r["leer"])
        if not cg["empty"]:
            assert cg["D"] == pytest.approx(r["dA"], abs=1e-5)
        val, state = E.ip_milp(inst, 20.0)
        assert state == r["state"]
        if state == "optimal":
            assert val == pytest.approx(r["ip"], abs=1e-9)
