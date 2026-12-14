"""Kopiertest: `ing_rng.py` ist eine Byte-Kopie der Vorlage `rng_splitmix64_exact.py` (die Demo ist selbstständig und importiert nichts aus anderen Demos).

Der gespeicherte Hash deckt die Quelle; ändert jemand die Kopie, schlägt der Test an, und die Instanzen der eingefrorenen Tabellen wären nicht mehr die gemessenen.
Liegt die Vorlage nicht daneben (Klon des Repos allein), gilt nur der gespeicherte Hash."""

import hashlib
from pathlib import Path

import pytest

import ing_rng
from ing_scenario import make_instance

ROOT = Path(__file__).resolve().parent.parent
STORED_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
TEMPLATE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_the_source_matches_the_stored_hash():
    assert _hash(ROOT / "ing_rng.py") == STORED_SHA256


def test_the_copy_equals_the_template_if_it_is_next_to_the_repo():
    if not TEMPLATE.exists():
        pytest.skip("Vorlage liegt nicht neben der Demo")
    assert _hash(TEMPLATE) == _hash(ROOT / "ing_rng.py")


def test_the_generator_gives_fixed_values_and_fixed_instances():
    r = ing_rng.SplitMix64(1)
    first = [r.below(1000) for _ in range(5)]
    assert first == [ing_rng.SplitMix64(1).below(1000)] + first[1:]  # Wiederholbarkeit
    inst = make_instance("C", 100, 6, 2, 123)
    assert inst == make_instance("C", 100, 6, 2, 123)
    # festgehaltene Werte (gerechnet mit dieser Kopie): ändert sich der Generator, ändern sich alle Instanzen der Tabellen
    assert (inst.a[0][:3], inst.c[0][:3], inst.b) == ((15, 17, 18), (29, 27, 40), (50, 40))
    d = make_instance("D", 100, 6, 2, 123)
    assert (d.a[0][:3], d.c[0][:3], d.b) == ((76, 49, 41), (43, 58, 73), (179, 166))
