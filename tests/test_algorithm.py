"""Kern gegen Handrechnung (DEMO-PLAYBOOK §1b): die vier Handbeispiele H1, G2, G3, G4 mit ihren Werten, Zertifikaten und den Einzelteilen (Rucksack, beide Lagrange-Funktionen, Subgradienten-Weg).

Handrechnung H1 (c = ((4,7,1,8),(5,2,1,8)), a = ((1,2,2,3),(2,4,2,1)), b = (5,4)): Optimum 20 (zwei Optima (1,1,1,2) und (1,1,2,2), 1-basiert), LP 31/2, D_A 35/2, D_B 31/2;
geschlossener Anteil (35/2 - 31/2) / (20 - 31/2) = 2 / 4,5 = 4/9; aufgerundet ⌈D_A⌉ = 18 gegen Optimum 20."""

from fractions import Fraction as F

import numpy as np
import pytest

import ing_certificate as K
import ing_dual as D
import ing_enum as N
import ing_exact as E
import ing_knapsack as KN
import ing_subgrad as SG
from ing_scenario import FIXED_INSTANCES

# (IP, LP, D_A, D_B) von Hand gerechnet
HAND = {"H1": (20, 15.5, 17.5, 15.5), "G2": (29, 25, 25, 25), "G3": (12, 11.5, 12, 11.5), "G4": (15, 15, 15, 15)}


@pytest.mark.parametrize("name", list(HAND))
def test_values_of_the_handbook_examples(name):
    inst = FIXED_INSTANCES[name]
    ip, lp, da, db = HAND[name]
    assert E.ip_bruteforce(inst) == ip
    val, state = E.ip_milp(inst)
    assert (val, state) == (ip, "optimal")
    assert E.lp_bound(inst) == pytest.approx(lp, abs=1e-9)
    assert D.dual_A_cg(inst)["D"] == pytest.approx(da, abs=1e-6)
    assert N.dual_A_enum(inst) == pytest.approx(da, abs=1e-9)
    assert N.dual_A_lamspace(inst) == pytest.approx(da, abs=1e-6)
    assert D.dual_B(inst)[0] == pytest.approx(db, abs=1e-7)


def test_h1_share_and_rounding_by_hand(h1):
    ip, lp, da, _ = HAND["H1"]
    assert (da - lp) / (ip - lp) == pytest.approx(4 / 9)
    assert np.ceil(da) == 18 and np.ceil(lp) == 16 and ip == 20


def test_h1_certificates_pass_in_exact_fractions(h1):
    cert = K.CERTIFICATES["H1"]
    assert K.check_lp_certificate(h1, cert["lp_x"], cert["lp_u"], cert["lp_mu"]) == F(31, 2)
    assert K.check_hull_certificate(h1, cert["hull_theta"], cert["hull_lam"]) == F(35, 2)


@pytest.mark.parametrize("name", list(K.CERTIFICATES))
def test_every_certificate_passes_and_gives_the_hand_values(name):
    inst = FIXED_INSTANCES[name]
    cert = K.CERTIFICATES[name]
    _, lp, da, _ = HAND[name]
    assert float(K.check_lp_certificate(inst, cert["lp_x"], cert["lp_u"], cert["lp_mu"])) == pytest.approx(lp)
    assert float(K.check_hull_certificate(inst, cert["hull_theta"], cert["hull_lam"])) == pytest.approx(da)


def test_the_exact_lagrange_functions_at_the_certificate_prices(h1):
    cert = K.CERTIFICATES["H1"]
    assert K.lagrange_A_exact(h1, cert["hull_lam"]) == F(35, 2)
    assert K.lagrange_B_exact(h1, cert["lp_mu"]) == F(31, 2)


def test_knapsack_at_the_handbook_prices(h1):
    """Maschine 1 von H1 bei lambda = (1, 8, 2, 9): Gewinne (-3, 1, 1, 1), Gewichte (1, 2, 2, 3), Kapazität 5: ganzzahlig 2, LP-Schranke 7/3."""
    c, a, b = h1.arrays()
    v = np.array([1, 8, 2, 9]) - c[0]
    val, x = KN.knap_max(v, a[0], int(b[0]))
    assert val == 2.0 and int(np.dot(x, a[0])) <= 5
    assert KN.knap_lp_bound(v, a[0], int(b[0])) == pytest.approx(7 / 3)


def test_lagrange_values_at_the_handbook_prices(h1):
    """L_A(1, 8, 2, 9) = 20 - (2 + 6) = 12 (Maschine 2: Gewinne (-4, 6, 1, 1), Rucksack 6); L_B(0) = Summe der Zeilenminima = 4 + 2 + 1 + 8 = 15."""
    assert D.lagrange_A(h1, [1, 8, 2, 9])[0] == pytest.approx(12.0)
    assert D.lagrange_B(h1, [0.0, 0.0])[0] == pytest.approx(15.0)


def test_error_finders_a_shifted_price_misses_the_optimum_of_the_dual(h1):
    """Ein Fehlerfinder muss einen eingebauten Fehler sehen: ein verschobener Preis verfehlt den Dual-Wert, das Zertifikat wird abgelehnt."""
    cert = K.CERTIFICATES["H1"]
    lam = list(cert["hull_lam"])
    lam[0] = lam[0] + 5
    assert K.lagrange_A_exact(h1, lam) != F(35, 2)
    mu = list(cert["lp_mu"])
    mu[0] = mu[0] + 2
    assert K.lagrange_B_exact(h1, mu) != F(31, 2)
    with pytest.raises(ValueError):
        K.check_hull_certificate(h1, cert["hull_theta"], lam)
    with pytest.raises(ValueError):
        K.check_lp_certificate(h1, cert["lp_x"], cert["lp_u"], mu)


def test_error_finder_capacity_change_changes_the_optimum(h1):
    from ing_scenario import Instance

    changed = Instance(h1.c, h1.a, (4, 2))
    assert E.ip_bruteforce(changed) != 20


def test_a_set_that_does_not_fit_is_rejected_in_the_hull_certificate(h1):
    cert = K.CERTIFICATES["H1"]
    bad = [(0, (1, 1, 1, 1), F(1))] + [t for t in cert["hull_theta"] if t[0] == 1]
    with pytest.raises(ValueError):
        K.check_hull_certificate(h1, bad, cert["hull_lam"])


def test_a_knapsack_solver_with_negative_capacity_is_refused():
    with pytest.raises(ValueError):
        KN.knap_max(np.array([1.0]), np.array([1]), -1)


def test_subgradient_paths_stay_below_the_exact_dual_values(h1):
    da, db = 17.5, 15.5
    pa = SG.run_A(h1, da, 60)
    pb = SG.run_B(h1, db, 60)
    assert max(pa["L"]) <= da + 1e-9 and max(pb["L"]) <= db + 1e-9
    assert all(x <= y + 1e-12 for x, y in zip(pa["best"], pa["best"][1:])) and all(x <= y + 1e-12 for x, y in zip(pb["best"], pb["best"][1:]))
    assert pa["best"][-1] == pytest.approx(da, abs=0.5) and pb["best"][-1] == pytest.approx(db, abs=0.5)


def test_every_fixed_instance_has_a_hand_value_and_a_certificate():
    assert set(FIXED_INSTANCES) == set(HAND) == set(K.CERTIFICATES)
