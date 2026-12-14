"""Gemeinsame Fixtures: die Handbeispiele der Demo (DEMO-PLAYBOOK §1b); H1 ist die Mini-Instanz, an der jede Einheit von Hand geprüft wird."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ing_scenario import FIXED_INSTANCES  # noqa: E402


@pytest.fixture
def h1():
    """H1: 4 Aufträge, 2 Maschinen. Handrechnung: IP 20, LP 31/2, D_A 35/2, D_B 31/2 (siehe tests/test_algorithm.py)."""
    return FIXED_INSTANCES["H1"]


@pytest.fixture
def g2():
    return FIXED_INSTANCES["G2"]


@pytest.fixture
def g3():
    return FIXED_INSTANCES["G3"]


@pytest.fixture
def g4():
    return FIXED_INSTANCES["G4"]
