"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; Permalink-Grenzen; jedes Preset rechnet den Fall, den seine Hilfe verspricht."""

import pytest

import ing_constants as C
import ing_evaluation as ev
import ing_presets as P
from ing_scenario import INSTANCE_CHOICES


def test_every_preset_has_help_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert "inst" in preset, name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_control_bounds():
    for name, preset in C.PRESETS.items():
        assert preset["inst"] in INSTANCE_CHOICES, name
        assert C.N_MIN <= preset.get("n", C.DEFAULT_N) <= C.N_MAX
        assert C.M_MIN <= preset.get("m", C.DEFAULT_M) <= C.M_MAX
        assert C.KAPPA_MIN <= preset.get("kappa", C.DEFAULT_KAPPA) <= C.KAPPA_MAX
        assert (preset.get("kappa", C.DEFAULT_KAPPA) - C.KAPPA_MIN) % C.KAPPA_STEP == 0
        assert 0 <= preset.get("seed", C.DEFAULT_SEED) <= C.SEED_MAX


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    p = C.PRESETS[first]
    assert ev.Settings(p["inst"], p.get("n", C.DEFAULT_N), p.get("m", C.DEFAULT_M), p.get("kappa", C.DEFAULT_KAPPA), p.get("seed", C.DEFAULT_SEED)) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_no_two_presets_set_the_same_values():
    full = []
    for preset in C.PRESETS.values():
        full.append(tuple(preset.get(k, P.SETTING_SPECS[s].default) for k, s in P.PRESET_KEYS.items()))
    assert len(set(full)) == len(full)


@pytest.mark.parametrize("name, want", [
    ("Lehrbeispiel H1: 4 Fahrten, 2 Fahrzeuge", ("success", 17.5)),
    ("Gegenbeispiel G2: Lagrange schließt nichts", ("warning", 25.0)),
    ("Lücke ganz geschlossen (G3)", ("success", 12.0)),
    ("Lockere Kapazität: keine LP-Lücke (G4)", ("info", 15.0)),
])
def test_handbook_presets_show_what_their_help_promises(name, want):
    p = C.PRESETS[name]
    ex = ev.solve_exact(ev.settings_instance(ev.Settings(p["inst"])))
    kind, _ = ev.verdict_prices(ex)
    assert kind == want[0]
    assert ex.dA == pytest.approx(want[1], abs=1e-6)


def test_random_presets_have_a_proven_optimum_and_an_lp_gap():
    for name in ("Zufallsinstanz Typ C (n = 20, m = 3)", "Zufallsinstanz Typ D (n = 20, m = 3)"):
        p = C.PRESETS[name]
        ex = ev.solve_exact(ev.settings_instance(ev.Settings(p["inst"], p["n"], p["m"], p["kappa"], p["seed"])))
        assert ex.ip_state == "optimal" and ex.ip - ex.lp > 1e-6 and ex.dA - ex.lp > 1e-6, name
        share = ev.closed_share(ex)
        assert 0 < share <= 100.0 + 1e-6, name
