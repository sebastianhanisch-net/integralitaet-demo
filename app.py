"""Wann Lagrange mehr als die LP bringt - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zwei Lagrange-Relaxationen derselben Zuordnungsaufgabe (Fahrten auf Fahrzeuge, erfundene Daten): die eine hat die Ganzzahligkeitseigenschaft und endet exakt bei der LP,
die andere nicht und liegt darüber. Aufbau nach DEMO-PLAYBOOK §2 (fester Kopf, Presets in der Seitenleiste, Experimente mit Verdikt, Annahmen, Formeln zuletzt).

Lauffähig mit: streamlit run app.py
"""

import math

import pandas as pd
import streamlit as st

import ing_certificate as K
import ing_constants as C
import ing_evaluation as ev
import ing_tables as T
from ing_layout import dunkles_design, kopf_css
from ing_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from ing_rng import SplitMix64
from ing_scenario import FIXED_INSTANCES, FIXED_TITLES, INSTANCE_CHOICES, Instance, make_instance
from ing_visualization import build_histogram, build_paths, build_share, build_size, build_subproblem

st.set_page_config(page_title="Wann Lagrange mehr als die LP bringt – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _exact(inst: Instance) -> ev.Exact:
    return ev.solve_exact(inst)


@st.cache_data(show_spinner=False)
def _paths(inst: Instance, relax: str, evals: int) -> dict:
    return ev.run_paths(inst, _exact(inst), relax, evals)


@st.cache_data(show_spinner=False)
def _lp_and_prices(inst: Instance):
    """LP-Preise u* (Zuordnung) und mu* (Kapazität) und die Preise des besten Duals A; None, wenn die LP unzulässig ist."""
    import ing_dual as D
    import ing_exact as E

    sol = E.lp_solution(inst)
    if sol is None:
        return None
    da = D.dual_A_cg(inst)
    db, mu_b = D.dual_B(inst)
    return dict(lp=sol["value"], u=sol["u"], mu=sol["mu"], lam_best=None if da["lam_best"] is None else da["lam_best"], mu_dual=mu_b)


@st.cache_data(show_spinner=False)
def _tables():
    return T.load_tables()


def _cell_stats(rows, **flt):
    return T.gap_stats(T.select(rows, **flt))


def _zahl(x, nd=2):
    return ev.de(x, nd)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in ing_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Wann Lagrange mehr als die LP bringt")
st.markdown(
    """
**Lagrange-Relaxation und Integralität.** Man bestraft eine Nebenbedingung mit **Preisen** und löst den Rest als **Teilproblem**; die beste Schranke daraus ist das **Lagrange-Dual**.
Hat das Teilproblem die **Ganzzahligkeitseigenschaft (Integrality Property)**, endet das Dual exakt bei der **LP-Relaxation**; ohne sie liegt es mindestens so hoch, meist darüber; ob es echt darüber liegt und wie viel, hängt an der Instanz.
Die Demo rechnet **zwei Relaxationen derselben Zuordnungsaufgabe** (Fahrten auf Fahrzeuge, erfundene Daten, ein Anwendungsbeispiel, keine Beratung) mit exakten Dual-Werten, einer Größenreihe und einem Gegenbeispiel.
Nicht zu verwechseln mit `lagrange-kkt-demo`: Dort geht es um Lagrange-Multiplikatoren und KKT-Bedingungen der nichtlinearen Optimierung, nicht um die Relaxation ganzzahliger Programme.

Weiter unten: **🔬 Experimente 1 bis 6**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert die Relaxation", expanded=True):
    st.markdown(
        """
1. **Die Aufgabe:** n Aufträge (Fahrten) sollen auf m Maschinen (Fahrzeuge) verteilt werden, jeder Auftrag auf genau eine, je Fahrzeug höchstens b_i Stunden; gesucht ist der billigste Plan. Das ist die **verallgemeinerte Zuordnung (GAP)**; **IP** heißt ihr ganzzahliges Optimum, **LP** die Relaxation mit teilbaren Zuordnungen.
2. **Relaxation A (Zuordnung bestrafen):** „jeder Auftrag genau einmal“ wird mit Preisen λ_j in die Zielfunktion geholt. Jedes Fahrzeug löst dann für sich ein **Rucksack-Problem** (welche Aufträge sich bei den Preisen lohnen und in die Stunden passen). Der Rucksack ist ein schweres Teilproblem **ohne** Ganzzahligkeitseigenschaft: seine LP-Relaxation kann über dem ganzzahligen Wert liegen.
3. **Relaxation B (Kapazität bestrafen):** „höchstens b_i Stunden“ wird mit Preisen μ_i ≥ 0 bestraft. Jeder Auftrag nimmt dann einfach die **billigste Maschine** (Kosten plus Preis mal Stunden). Dieses Teilproblem hat die Ganzzahligkeitseigenschaft: seine LP-Ecken sind ganzzahlig.
4. **Warum das den Unterschied macht (Geoffrion 1974, Lesestufe K/S, vor Veröffentlichung am Original prüfen):** Das Lagrange-Dual ist der LP-Wert über der konvexen Hülle der Lösungen, die für die **nicht relaxierten** Bedingungen zulässig sind, **geschnitten mit den relaxierten (dualisierten)** Bedingungen; Voraussetzung ist eine endliche Menge (hier endlich viele 0/1-Punkte). Hat das Teilproblem die Eigenschaft, ist die Hülle das LP-Polytop und der Dual-Wert gleich der LP. Ohne sie ist er mindestens so groß; **ob er echt größer ist, entscheidet die Instanz** (Experimente 3 und 5).
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Instanz**")
    inst_choice = st.selectbox(
        "Instanz", INSTANCE_CHOICES, key="inst_select", format_func=lambda k: FIXED_TITLES.get(k, k),
        help="Vier von Hand nachrechenbare Beispiele (H1, G2, G3, G4) oder eine Zufallsinstanz vom Typ C (Kosten und Verbrauch unabhängig) oder D (Kosten und Verbrauch gegenläufig).",
    )
    is_random = inst_choice.startswith("Zufall")
    if not is_random:
        st.caption("Die Handbeispiele sind fest: n, m, Kapazität und Zufalls-Seed gelten nur für Zufallsinstanzen und sind hier gesperrt.")
    n = st.slider("Aufträge n", *bounds("n_slider"), key="n_slider", disabled=not is_random, help="Anzahl der Fahrten (live bis 20: Aufzählung und Spaltengenerierung bleiben schnell).")
    m = st.slider("Maschinen m", *bounds("m_slider"), key="m_slider", disabled=not is_random, help="Anzahl der Fahrzeuge.")
    kappa = st.slider(
        "Kapazität in % der mittleren Last", *bounds("kappa_slider"), step=C.KAPPA_STEP, key="kappa_slider", disabled=not is_random,
        help="b_i = ⌊Kapazität · Summe der Verbräuche der Maschine ÷ m⌋; größer heißt lockerer. Bei 80 % kann eine Instanz unzulässig sein (Experiment 6).",
    )
    seed = st.number_input("Zufalls-Seed der Instanz", *bounds("seed_input"), key="seed_input", step=1, disabled=not is_random)
    st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed, disabled=not is_random)

sync_query_params({"inst_select": inst_choice, "n_slider": int(n), "m_slider": int(m), "kappa_slider": int(kappa), "seed_input": int(seed)})

settings = ev.Settings(inst_choice, int(n), int(m), int(kappa), int(seed))
inst = ev.settings_instance(settings)
with st.spinner("Rechne LP, beide Duale und das ganzzahlige Optimum (bei n = 20 und m = 5 bis etwa 2 Sekunden) …"):
    ex = _exact(inst)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis für die gewählte Instanz")
st.caption(f"Instanz: {FIXED_TITLES.get(inst_choice, inst_choice)}; {inst.n} Aufträge, {inst.m} Maschinen, Kapazitäten (Stunden) {', '.join(str(v) for v in inst.b)}. Alle Daten erfunden. Kosten in Euro-Einheiten.")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("LP-Relaxation", _zahl(ex.lp) if ex.lp is not None else "unzulässig", help="Zuordnungen teilbar (0 ≤ x ≤ 1); untere Schranke.")
m2.metric("B: Kapazität bestraft (D_B)", _zahl(ex.dB), help="Lagrange-Dual der Kapazität-Relaxation; gleich der LP (LP-Dualität).")
da_delta = None if (ex.lp is None or ex.dA_empty) else f"{ev.de(ex.dA - ex.lp)} gegen LP"
m3.metric("A: Zuordnung bestraft (D_A)", _zahl(ex.dA), delta=da_delta, delta_color="normal", help="Lagrange-Dual der Zuordnungs-Relaxation (exakt, Spaltengenerierung).")
m4.metric("Ganzzahliges Optimum (IP)", _zahl(ex.ip) if ex.ip is not None else "–", delta="bewiesen" if ex.ip_state == "optimal" else ("unzulässig" if ex.ip_state == "unzulaessig" else "nicht bewiesen"), delta_color="off",
          help="milp (HiGHS) mit mip_rel_gap = 0; nur Status 'optimal' gilt als bewiesen.")
share = ev.closed_share(ex)
m5.metric("Anteil der LP-Lücke, den A schließt", ev.pct(share) if share is not None else "–", delta="Zähler D_A − LP, Nenner IP − LP", delta_color="off",
          help="Nur mit bewiesenem IP und vorhandener LP-Lücke.")
with st.expander("Daten der Instanz (erfunden)"):
    jobs = [f"A{j + 1}" for j in range(inst.n)]
    st.markdown("**Kosten c (Zeile = Maschine, Spalte = Auftrag)**")
    st.dataframe(pd.DataFrame(inst.c, index=[f"M{i + 1}" for i in range(inst.m)], columns=jobs), width="stretch")
    st.markdown("**Verbrauch a (Stunden)**")
    st.dataframe(pd.DataFrame(inst.a, index=[f"M{i + 1}" for i in range(inst.m)], columns=jobs), width="stretch")

st.markdown("## ❓ Kernfrage: Was bringt das Lagrange-Dual über die LP hinaus?")
kind, text = ev.verdict_prices(ex)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Zwei Preise für dieselbe Aufgabe")
st.caption(
    "Das Subgradientenverfahren legt Preise fest, bis die Schranke dem exakten Dual-Wert nahe kommt. Schritt: Polyak mit dem exakten Dual-Wert als Bezugswert (nur zum Anzeigen des Wegs, in der Praxis ist er unbekannt), "
    "Zähleinheit: Auswertungen von L (alle Teilprobleme einmal gelöst). Die Linien zeigen die exakten Werte; der Weg hängt auch von Schrittregel, Startpunkt und der Form der jeweiligen Funktion ab."
)
c1, c2 = st.columns(2)
relax = c1.radio("Relaxation", ("A", "B", "beide"), index=2, horizontal=True, key="relax_radio",
                 format_func=lambda k: {"A": "A: Zuordnung bestraft", "B": "B: Kapazität bestraft", "beide": "beide"}[k])
evals = c2.slider("Auswertungen von L", C.SUBGRAD_MIN, C.SUBGRAD_MAX, C.DEFAULT_SUBGRAD, step=10, key="evals_slider")
paths = _paths(inst, relax, int(evals))
if paths:
    st.plotly_chart(build_paths(ex, paths), width="stretch", key="paths_chart")
kind, text = ev.verdict_path(ex, paths, int(evals))
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Das Teilproblem prüfen")
st.caption("Der Rucksack je Maschine (Relaxation A) gegen seine LP-Relaxation, und Teilproblem B am selben Preisvektor. Live gerechnet, Millisekunden.")
pinfo = _lp_and_prices(inst)
if pinfo is None:
    st.warning("Die LP dieser Instanz ist unzulässig: es gibt keine LP-Preise u* und keine Preise λ* zum Prüfen.")
else:
    e1, e2 = st.columns(2)
    mode = e1.radio("Preisvektor", C.PRICE_MODES, index=1, key="price_mode", help="λ_j = Preis von Auftrag j (Relaxation A), μ_i = Preis einer Stunde auf Maschine i (Relaxation B).")
    price_seed = e2.number_input("Zufalls-Seed der Zufallspreise", 0, 999999, C.DEFAULT_PRICE_SEED, step=1, key="price_seed", disabled=(mode != "Zufallspreise"))
    manual_text = ""
    if mode == "Von Hand":
        manual_text = st.text_input(f"Preise λ_1 bis λ_{inst.n} (Zahlen, durch Komma getrennt)", key="price_text", placeholder="zum Beispiel 1, 8, 2, 9 (für H1)")
    lam, mu, price_ok = None, None, True
    cmean = sum(sum(r) for r in inst.c) / (inst.n * inst.m)
    if mode == "Zufallspreise":
        rr = SplitMix64(int(price_seed) * 13 + 7)
        lam = [cmean * (0.4 + 1.2 * rr.random()) for _ in range(inst.n)]
        mu = [3.0 * rr.random() for _ in range(inst.m)]
    elif mode == "Preise u* der LP":
        lam, mu = list(pinfo["u"]), list(pinfo["mu"])
    elif mode == "Beste Preise λ* (Dual A)":
        if pinfo["lam_best"] is None:
            st.warning("Die Hülle ist leer (D_A = +∞): es gibt keine besten Preise λ*.")
            price_ok = False
        else:
            lam = list(pinfo["lam_best"])
            mu = list(pinfo["mu_dual"]) if pinfo["mu_dual"] is not None else list(pinfo["mu"])
    else:
        try:
            lam = [float(t) for t in manual_text.replace(";", ",").split(",") if t.strip()]
        except ValueError:
            lam = []
        if len(lam) != inst.n:
            st.info(f"Bitte {inst.n} Zahlen eingeben (Kommas trennen, Dezimalpunkt für Dezimalstellen); angezeigt wird erst dann etwas.")
            price_ok = False
        mu = list(pinfo["mu"])
    if price_ok:
        rows = ev.subproblem_values(inst, lam)
        bres = ev.subproblem_B(inst, mu)
        toggle = st.toggle("Rucksack durch seine LP-Relaxation ersetzen", key="lp_toggle",
                           help="Ersetzt in Relaxation A jeden Rucksack durch seine LP-Relaxation: das Dual wird dann zur LP.")
        tab = pd.DataFrame(
            [{"Maschine": r["machine"], "ganzzahliger Rucksack": r["int"], "LP-Schranke": r["lpb"], "Aufschlag": r["lpb"] - r["int"], "gewählte Aufträge": ", ".join(str(j) for j in r["chosen"]) or "–"} for r in rows])
        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(build_subproblem(rows), width="stretch", key="sub_chart")
        with right:
            st.dataframe(tab, hide_index=True, width="stretch", column_config={
                "ganzzahliger Rucksack": st.column_config.NumberColumn(format="%.3f"), "LP-Schranke": st.column_config.NumberColumn(format="%.3f"), "Aufschlag": st.column_config.NumberColumn(format="%.3f")})
        sum_lam = float(sum(lam))
        l_int = sum_lam - sum(r["int"] for r in rows)
        l_lp = sum_lam - sum(r["lpb"] for r in rows)
        t1, t2, t3 = st.columns(3)
        if toggle:
            t1.metric("L mit LP-Rucksack an diesen Preisen", _zahl(l_lp), help="Σλ − Σ LP-Schranken; höchstens so groß wie die LP.")
            t2.metric("LP", _zahl(pinfo["lp"]))
            t3.metric("Abstand", _zahl(pinfo["lp"] - l_lp), delta_color="off", delta="LP − L")
        else:
            t1.metric("L_A an diesen Preisen (ganzzahliger Rucksack)", _zahl(l_int), help="Σλ − Σ ganzzahlige Rucksack-Werte; höchstens so groß wie D_A.")
            t2.metric("D_A (exakt)", _zahl(ex.dA))
            t3.metric("Abstand", _zahl(ex.dA - l_int) if math.isfinite(ex.dA) else "–", delta_color="off", delta="D_A − L_A")
        u_rows = ev.subproblem_values(inst, pinfo["u"])
        lu_int = float(sum(pinfo["u"])) - sum(r["int"] for r in u_rows)
        lu_lp = float(sum(pinfo["u"])) - sum(r["lpb"] for r in u_rows)
        st.markdown(
            f"**An den Preisen u\\* der LP** (Dualwerte der Zuordnungsbedingung): mit LP-Rucksack ist das Dual **{_zahl(lu_lp)}**, die LP ist **{_zahl(pinfo['lp'])}** (gleich: das ist der Mechanismus hinter Geoffrion); "
            f"mit ganzzahligem Rucksack ist L_A(u\\*) = **{_zahl(lu_int)}**, also {_zahl(lu_int - pinfo['lp'])} darüber."
        )
        kind, text = ev.verdict_subproblem(rows, 0 if bres["integral"] else 1, 1, 0 if bres["equal"] else 1)
        getattr(st, kind)(text)
    tp = _tables()["teilproblem"]
    st.markdown("**Zählung über viele Preisvektoren (eingefroren, Erzeuger `tools/ing_make_tables.py`)**")
    tp_rows = []
    for rec in tp:
        tp_rows.append({
            "Typ": rec["typ"], "Instanzen": rec["instances"], "Aufträge n, Maschinen m, Kapazität": f"{rec['n']}, {rec['m']}, {rec['kappa']} %",
            "Rucksäcke (Instanz × Preisvektor × Maschine)": rec["rucksaecke"], "LP-Schranke über dem ganzzahligen Wert": rec["a_lp_gt_int"],
            "mittlerer Aufschlag (nur diese)": f"{100 * rec['a_rel_mean']:.2f} %".replace(".", ","), "Teilproblem B: Preisvektoren": rec["b_vectors"], "B: LP-Ecke nicht ganzzahlig": rec["b_nonintegral"],
            "Instanzen mit L_A(u*) > LP": f"{rec['u_LA_gt_lp']} von {rec['u_instances']}"})
    st.dataframe(pd.DataFrame(tp_rows), hide_index=True, width="stretch")
    st.caption("Zufallspreise: λ_j = mittlere Kosten × (0,4 bis 1,6), μ_i zufällig 0 bis 3; nicht die Preise nahe dem Optimum λ* (siehe die Zeile „Preise u* der LP“).")

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Das Raster")
tables = _tables()
raster_rows = T.part_rows("raster", tables)
st.caption(f"Eingefroren (Erzeuger `tools/ing_make_tables.py`): n = {C.RASTER_N}, {C.RASTER_REPS} Instanzen je Zelle (Typ × Kapazität × m), insgesamt {len(raster_rows)} Instanzen; bewiesenes Optimum per milp mit mip_rel_gap = 0, höchstens {int(tables['raster']['tlim'])} Sekunden je Lauf.")
r1, r2, r3 = st.columns(3)
r_typ = r1.selectbox("Typ", C.RASTER_TYPES, key="raster_typ", format_func=lambda t: {"C": "C: Kosten und Verbrauch unabhängig", "D": "D: Kosten und Verbrauch gegenläufig"}[t])
r_kappa = r2.selectbox("Kapazität in % der mittleren Last", C.RASTER_KAPPA, index=2, key="raster_kappa")
r_m = r3.radio("Maschinen m", C.RASTER_M, horizontal=True, key="raster_m")
cell = _cell_stats(raster_rows, typ=r_typ, kappa=r_kappa, m=r_m)
all_cells = {}
for mm in C.RASTER_M:
    for ty in C.RASTER_TYPES:
        for kp in C.RASTER_KAPPA:
            all_cells[f"Typ {ty}, m = {mm}, Kapazität {kp} %"] = _cell_stats(raster_rows, typ=ty, kappa=kp, m=mm)
kind, text = ev.verdict_raster(cell, r_typ, r_kappa, r_m, C.RASTER_N, ev.raster_exceptions(all_cells), len(all_cells), len(raster_rows))
getattr(st, kind)(text)
if cell["shares"]:
    st.plotly_chart(build_histogram(T.histogram(cell["shares"])), width="stretch", key="hist_chart")
    st.caption("Verteilung des geschlossenen Anteils (D_A − LP) ÷ (IP − LP) über die Instanzen dieser Zelle mit LP-Lücke; Zähleinheit: Instanzen.")
with st.expander("Alle Zellen des Rasters"):
    table = []
    for name, stt in all_cells.items():
        table.append({"Zelle": name, "Instanzen": stt["total"], "bewiesen": stt["proven"], "LP-Lücke": stt["lp_gap"], "D_A > LP": stt["dA_gt_lp"], "D_A = IP": stt["dA_eq_ip"],
                      "⌈D_A⌉ = IP": stt["ceil_dA_eq_ip"], "⌈LP⌉ = IP": stt["ceil_lp_eq_ip"], "Anteil Mittel (%)": stt["share_mean"], "Anteil Median (%)": stt["share_median"], "Anteil Minimum (%)": stt["share_min"]})
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch", column_config={
        "Anteil Mittel (%)": st.column_config.NumberColumn(format="%.1f"), "Anteil Median (%)": st.column_config.NumberColumn(format="%.1f"), "Anteil Minimum (%)": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Zähler und Nenner: Zählungen in Instanzen mit bewiesenem Optimum; „D_A > LP“ nur unter den Instanzen mit LP-Lücke. Unzulässige und unbewiesene Instanzen stehen in den Spalten „Instanzen“ minus „bewiesen“.")

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Die Größe n")
size_rows = T.part_rows("groesse", tables)
tab_gap, tab_blocks = st.tabs(["GAP: Aufträge n", "Gegenfall: Blöcke mit Kopplungen"])
with tab_gap:
    st.caption("Eingefroren: n = 10, 20, 40, 80; Instanzen je Zelle (Typ × Kapazität): 20 bei m = 3, 12 bei m = 5. Zähleinheit: Instanzen mit bewiesenem Optimum.")
    s1, s2, s3 = st.columns(3)
    s_m = s1.radio("Maschinen m", C.SIZE_M, horizontal=True, key="size_m")
    s_typ = s2.selectbox("Typ", ("beide",) + C.SIZE_TYPES, key="size_typ")
    s_kappa = s3.selectbox("Kapazität in % der mittleren Last", ("beide",) + C.SIZE_KAPPA, key="size_kappa")
    flt = {"m": s_m}
    if s_typ != "beide":
        flt["typ"] = s_typ
    if s_kappa != "beide":
        flt["kappa"] = s_kappa
    series = [dict(n=nn, st=_cell_stats(size_rows, n=nn, **flt)) for nn in C.SIZE_N]
    label = f"m = {s_m}, Typ {s_typ}, Kapazität {s_kappa}" + (" %" if s_kappa != "beide" else "")
    kind, text = ev.verdict_size(series, label)
    getattr(st, kind)(text)
    g1, g2 = st.columns(2)
    g1.plotly_chart(build_size(series), width="stretch", key="size_chart")
    g2.plotly_chart(build_share(series), width="stretch", key="share_chart")
    st.dataframe(pd.DataFrame([{"n": s["n"], "bewiesen": s["st"]["proven"], "nicht bewiesen": s["st"]["unproven"], "LP-Lücke (%)": s["st"]["rel_lp_gap"], "Lagrange-Lücke (%)": s["st"]["rel_lag_gap"],
                                "absolute Lagrange-Lücke": s["st"]["abs_lag_gap"], "Anteil geschlossen (%)": s["st"]["share_mean"], "D_A = IP": s["st"]["dA_eq_ip"], "⌈D_A⌉ = IP": s["st"]["ceil_dA_eq_ip"]} for s in series]),
                 hide_index=True, width="stretch", column_config={
                     "LP-Lücke (%)": st.column_config.NumberColumn(format="%.3f"), "Lagrange-Lücke (%)": st.column_config.NumberColumn(format="%.3f"),
                     "absolute Lagrange-Lücke": st.column_config.NumberColumn(format="%.2f"), "Anteil geschlossen (%)": st.column_config.NumberColumn(format="%.1f")})
with tab_blocks:
    st.caption("Zweite, andere Familie (Maximierung): n Blöcke mit je 6 Binärvariablen, eigener Rucksack je Block, zwei koppelnde Grenzen; 40 Instanzen je Blockzahl, erfundene Daten. "
               "Erwartung nach der Shapley-Folkman-Schranke (Udell und Boyd, Comput. Optim. Appl. 2016; Aubin und Ekeland 1976; Lesestufe K, am Original prüfen): im Dual-Optimum sind höchstens so viele Blöcke gebrochen wie Kopplungen.")
    block_rows = T.part_rows("bloecke", tables)
    bseries = [dict(n=nn, st=T.block_stats(T.select(block_rows, n=nn))) for nn in C.BLOCK_N]
    kind, text = ev.verdict_blocks(bseries)
    getattr(st, kind)(text)
    b1, b2 = st.columns(2)
    b1.plotly_chart(build_size(bseries), width="stretch", key="block_size_chart")
    b2.plotly_chart(build_share(bseries), width="stretch", key="block_share_chart")

st.markdown("---")

# --- Experiment 5 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Die Falle „Lagrange ist in jeder Instanz mit LP-Lücke besser“")
suche = tables["suche"]
tiny_gap = sum(r["lp_luecke"] for r in suche["familie1"] + suche["familie2"])
tiny_gt = sum(r["dA_gt_lp"] for r in suche["familie1"] + suche["familie2"])
size_all = T.gap_stats(size_rows + raster_rows)
kind, text = ev.verdict_false_claim(size_all["lp_gap"], size_all["dA_gt_lp"], tiny_gap, tiny_gt, len(suche["gegenbeispiele"]))
getattr(st, kind)(text)
st.markdown(
    "**Das Gegenbeispiel G2 (live, in Bruchrechnung geprüft).** 5 Fahrten, 2 Fahrzeuge, Kosten (4, 5, 3, 9, 2 | 6, 6, 9, 6, 8), Verbrauch (1, 1, 2, 1, 2 | 2, 1, 2, 2, 1), Kapazität (5, 2): "
    "Optimum 29, LP = D_A = D_B = 25. Der LP-Punkt liegt in der Hülle: Fahrzeug 1 fährt je zur Hälfte die Aufträge {1, 3, 5} und {1, 2, 3, 4}, Fahrzeug 2 je zur Hälfte {4} und {2, 5}; jeder Auftrag ist genau einmal gedeckt, die Kosten sind 25. "
    "Mit λ = (9, 10, 9, 10, 8) ist L_A(λ) = 25: schwache Dualität, also D_A = 25."
)
try:
    cert = K.CERTIFICATES["G2"]
    g2 = FIXED_INSTANCES["G2"]
    lp_val = K.check_lp_certificate(g2, cert["lp_x"], cert["lp_u"], cert["lp_mu"])
    hull_val = K.check_hull_certificate(g2, cert["hull_theta"], cert["hull_lam"])
    st.success(f"Zertifikate geprüft (Bruchrechnung): LP-Wert {lp_val}, Hülle-Wert {hull_val}, L_A(λ) = {K.lagrange_A_exact(g2, cert['hull_lam'])}, L_B(μ) = {K.lagrange_B_exact(g2, cert['lp_mu'])}.")
except ValueError as err:
    st.error(f"Das fest eingetragene Zertifikat von G2 stimmt nicht: {err}")
st.markdown("**Gegenlage:** G4 (Kapazität gelockert, LP-Lücke 0, nichts zu schließen) und Relaxation B (nie mehr als die LP) stehen in den Schnellstart-Szenarien.")
srows = []
for rec in suche["familie1"]:
    srows.append({"Familie": "1: a 1..4, c 1..9, b 3..8", "n": rec["n"], "m": rec["m"], "Instanzen": rec["instanzen"], "zulässig": rec["zulaessig"], "LP-Lücke": rec["lp_luecke"], "D_A > LP": rec["dA_gt_lp"], "D_A = LP": rec["dA_eq_lp"], "D_A = IP": rec["dA_eq_ip"]})
for rec in suche["familie2"]:
    srows.append({"Familie": f"2: {rec['unterfamilie']}, c 1..9", "n": rec["n"], "m": rec["m"], "Instanzen": rec["instanzen"], "zulässig": rec["zulaessig"], "LP-Lücke": rec["lp_luecke"], "D_A > LP": rec["dA_gt_lp"], "D_A = LP": rec["dA_eq_lp"], "D_A = IP": rec["dA_eq_ip"]})
st.dataframe(pd.DataFrame(srows), hide_index=True, width="stretch")
st.caption("Winzige Familien, Aufzählung als Wahrheit. Familie 2 wurde gezielt gewählt (viele exakte Füllungen), nachdem Familie 1 kein Gegenbeispiel brachte; „kein weiteres gefunden“ gilt nur in diesen Familien. "
           "Beim kapazitierten Standortproblem der Nachbar-Demo `kapazitierte-standortplanung-demo` liegt die Schranke bei lockerer Kapazität (500 %) nur in 8 von 20 Netzen über der LP (Zitat ihrer README, hier nicht gerechnet).")

st.markdown("---")

# --- Experiment 6 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 6: Unzulässigkeit erkennen")
st.caption("Kleine Zufallsinstanz (n = 10, m = 3, Kapazität 80 % der mittleren Last): die LP kann zulässig sein, obwohl kein ganzzahliger Plan existiert. Live gerechnet.")


def _find_infeasible():
    import ing_exact as E

    typ = st.session_state["e6_typ"]
    start = int(st.session_state["e6_seed"]) + 1
    for s in range(start, start + 150):
        cand = make_instance(typ, 80, 10, 3, s)
        if E.lp_bound(cand) is not None and E.ip_milp(cand, 5.0)[1] == "unzulaessig":
            st.session_state["e6_seed"] = s
            return
    st.session_state["e6_msg"] = f"Keine passende Instanz in den nächsten 150 Zufalls-Seeds ab {start}."


if "e6_msg" in st.session_state:
    st.warning(st.session_state.pop("e6_msg"))
x1, x2, x3 = st.columns([1, 1, 2])
e6_typ = x1.selectbox("Typ", C.SIZE_TYPES, key="e6_typ")
if "e6_seed" not in st.session_state:
    st.session_state["e6_seed"] = 1
e6_seed = x2.number_input("Zufalls-Seed", 0, 999999, key="e6_seed", step=1)
x3.button("🔎 Nächsten Zufalls-Seed ohne ganzzahligen Plan suchen", on_click=_find_infeasible, key="e6_search")
inst6 = make_instance(e6_typ, 80, 10, 3, int(e6_seed))
ex6 = _exact(inst6)
kind, text = ev.verdict_infeasible(ex6, e6_typ, int(e6_seed))
getattr(st, kind)(text)
if ex6.dA_empty:
    import ing_enum as N

    st.caption(f"Gegenprobe durch Aufzählung aller zulässigen Mengen: Hülle {'leer' if N.dual_A_enum(inst6) is None else 'nicht leer (Widerspruch zur Spaltengenerierung)'}. "
               "Dasselbe gilt für die Lehrnetz-Aussage der Nachbar-Demo `kapazitierte-standortplanung-demo` (dort: Kapazität relaxiert = LP).")
m6a, m6b, m6c = st.columns(3)
m6a.metric("LP-Relaxation", _zahl(ex6.lp) if ex6.lp is not None else "unzulässig")
m6b.metric("D_A", _zahl(ex6.dA))
m6c.metric("Ganzzahliges Optimum", _zahl(ex6.ip) if ex6.ip is not None else "unzulässig" if ex6.ip_state == "unzulaessig" else "–")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Das Teilproblem hat die Ganzzahligkeitseigenschaft** (Relaxation B) | Dann ist der Dual-Wert gleich der LP (LP-Dualität); die Messung prüft den Code, nicht den Satz. Hat das Teilproblem sie nicht (A), ist der Dual-Wert mindestens so groß, aber nicht immer größer (Experiment 5, G2). | `lagrange-schranke-demo` misst den Weg zum Dual-Wert, `lagrange-heuristik-demo` macht aus den Preisen eine Lösung |
| **Eine Familie ist die Welt:** GAP vom Typ C und D, Kapazität 80 bis 120 % | Die Zahlen gelten für diese erfundenen Familien (aus dem Gedächtnis nachgebaut, nicht an OR-Library-Dateien geprüft), nicht für andere Modelle: kapazitiertes Standortproblem, Set Cover und Rundreise sind hier **nicht gerechnet** (bei der Standortplanung zeigt `kapazitierte-standortplanung-demo` eine andere Größenordnung). „Nicht gemessen“ heißt nicht „kein Fall“. | – |
| **Die Größenreihe hält m und die Kapazität fest** | Der geschlossene Anteil sinkt bei GAP mit n (im Mittel, nicht in jeder Zelle und nicht in jedem Schritt); bei der Blockfamilie steigt er. Welcher Fall vorliegt, hängt von der Struktur ab, nicht von „viel Lagrange“. Die Reihe über n ist an m und die Größe des Optimums gekoppelt (nicht getrennt gemessen). | `dual-decomposition-demo` zerlegt mit Kopien (dort hilft die Zerlegung nur, wenn ein Teil eine ganzzahlige Hülle hat) |
| **Die Gegenbeispiel-Suche ist klein** | Gesucht wurde nur in winzigen, erzeugten Familien; „kein weiteres gefunden“ gilt nur dort, und die Familien wurden nacheinander gewählt: keine Seltenheitsaussage. | – |
| **Der Dual-Wert wird exakt gerechnet** (Spaltengenerierung mit Glättung, Aufzählung als Prüfer) | Das Subgradientenverfahren in Experiment 1 ist ein Weg zu diesem Wert, nicht ein einsetzbares Verfahren (der Bezugswert ist unbekannt). Die Wirkung von Glättung und Start der Spaltengenerierung ist nicht einzeln gemessen. | `lagrange-schranke-demo` |
| **Die Preise im Rucksack-Zähltest sind zufällig** | Zufallspreise sind nicht die Preise nahe dem Optimum λ*; Experiment 2 zeigt deshalb auch die Preise u* der LP. | – |
"""
)
st.markdown(
    "**Weitere Wege, die Lücke zu schließen (nicht gerechnet).** Surrogat-Dual, semi-Lagrange und erweiterte Lagrange-Funktion sind Wege über das klassische Lagrange-Dual hinaus (Glover; Karwan und Rardin 1979; "
    "Beltran, Tadonki und Vial 2006; Boland und Eberhard 2015; alle Lesestufe S, nur Titel und Kurzfassungen gesehen, am Original prüfen). Der Preis ist ein schwereres Teilproblem. "
    "Das Surrogat-Dual misst `rucksack-mehrdimensional-demo` an mehrzeiligen Rucksäcken. Hier ist dazu **nichts gemessen**."
)
st.markdown("**Namensvetter.** `lagrange-kkt-demo` behandelt Lagrange-Multiplikatoren und KKT-Bedingungen der nichtlinearen Optimierung, nicht die Relaxation ganzzahliger Programme.")

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind Kosten, Verbrauch und Kapazitäten (erfundene Zahlen); gesucht sind die untere Schranke, die ein Preisvektor liefert, und ihr bester Wert.

| Symbol | Bedeutung |
|---|---|
| $i = 1, \dots, m$ | Maschine (Fahrzeug) |
| $j = 1, \dots, n$ | Auftrag (Fahrt) |
| $c_{ij}$, $a_{ij}$, $b_i$ | Kosten, Verbrauch (Stunden) von Auftrag $j$ auf Maschine $i$, Kapazität (Stunden) von Maschine $i$; ganze Zahlen |
| $x_{ij}$ | 1, wenn Auftrag $j$ auf Maschine $i$ liegt |
| $\lambda_j$ | Preis der Zuordnungsbedingung von Auftrag $j$ (Relaxation A), frei |
| $\mu_i$ | Preis einer Stunde auf Maschine $i$ (Relaxation B), $\mu_i \ge 0$ |
| $X_i$ | zulässige Mengen von Maschine $i$ (Aufträge, die zusammen höchstens $b_i$ Stunden brauchen) |

**Modell (GAP).** Das ganzzahlige Optimum IP:

$$\mathrm{IP} = \min \sum_{i=1}^{m} \sum_{j=1}^{n} c_{ij}\, x_{ij}$$

$$\sum_{i=1}^{m} x_{ij} = 1 \quad (j = 1, \dots, n)$$

$$\sum_{j=1}^{n} a_{ij}\, x_{ij} \le b_i \quad (i = 1, \dots, m)$$

$$x_{ij} \in \{0, 1\}$$

Die **LP-Relaxation** ersetzt $x_{ij} \in \{0,1\}$ durch $0 \le x_{ij} \le 1$ und hat den Wert LP.

**Relaxation A (Zuordnung bestraft).** Mit freiem $\lambda$ zerfällt das Problem in einen Rucksack je Maschine:

$$L_A(\lambda) = \sum_{j=1}^{n} \lambda_j - \sum_{i=1}^{m} \max\Big\{ \sum_{j=1}^{n} (\lambda_j - c_{ij})\, x_{ij} \;:\; \sum_{j=1}^{n} a_{ij}\, x_{ij} \le b_i,\; x_{i\cdot} \in \{0,1\}^n \Big\}$$

$$D_A = \max_{\lambda} L_A(\lambda)$$

**Relaxation B (Kapazität bestraft).** Mit $\mu \ge 0$ nimmt jeder Auftrag die billigste Maschine:

$$L_B(\mu) = \sum_{j=1}^{n} \min_{i} \big( c_{ij} + \mu_i\, a_{ij} \big) - \sum_{i=1}^{m} \mu_i\, b_i$$

$$D_B = \max_{\mu \ge 0} L_B(\mu)$$

**Hülle (Geoffrion 1974, Lesestufe K/S).** $D_A$ ist der LP-Wert über der konvexen Hülle der zulässigen Maschinenmengen, geschnitten mit den relaxierten (dualisierten) Zuordnungsbedingungen, mit Gewichten $\theta_{iS}$ für Mengen $S \in X_i$ (endlich viele):

$$D_A = \min \Big\{ \sum_{i=1}^{m} \sum_{S \in X_i} \theta_{iS}\, c_i(S) \;:\; \sum_{S \in X_i} \theta_{iS} = 1 \;\; \forall i,\;\; \sum_{i=1}^{m} \sum_{S \in X_i,\, j \in S} \theta_{iS} = 1 \;\; \forall j,\;\; \theta \ge 0 \Big\}$$

Ist die Hülle leer (kein solches $\theta$), ist $D_A = +\infty$. Hat ein Teilproblem die Ganzzahligkeitseigenschaft, ist seine Hülle das LP-Polytop und der Dual-Wert gleich der LP.

**Ordnung der Schranken.**

$$D_B = \mathrm{LP} \;\le\; D_A \;\le\; \mathrm{IP}$$

Die erste Gleichheit ist LP-Dualität, die zweite Ungleichung schwache Dualität; ob $D_A > \mathrm{LP}$ gilt, entscheidet die Instanz (Gegenbeispiel G2).

**Geschlossener Anteil** (nur Instanzen mit $\mathrm{IP} > \mathrm{LP}$):

$$\text{Anteil} = \frac{D_A - \mathrm{LP}}{\mathrm{IP} - \mathrm{LP}}$$

**Familien.** Typ C: $a_{ij}$ gleichverteilt auf 5 bis 25, $c_{ij}$ unabhängig gleichverteilt auf 10 bis 50. Typ D: $a_{ij}$ gleichverteilt auf 1 bis 100, $c_{ij} = 111 - a_{ij} + u$ mit $u$ gleichverteilt auf $-10$ bis $10$.
Kapazität $b_i = \lfloor \kappa \sum_j a_{ij} / m \rfloor$, $\kappa$ = „Kapazität in Prozent der mittleren Last“ geteilt durch 100. Aus dem Gedächtnis nachgebaut, nicht an den OR-Library-Dateien geprüft.

**Literatur.** Geoffrion, A. M. (1974): Lagrangean relaxation for integer programming, Mathematical Programming Study 2, 82–114 (Lesestufe K/S, nicht im Volltext gelesen, am Original prüfen). Udell und Boyd (2016), Comput. Optim. Appl.; Aubin und Ekeland (1976): Schranke der Dualitätslücke für separable Probleme (Lesestufe K, am Original prüfen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
