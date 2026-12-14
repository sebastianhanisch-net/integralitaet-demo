"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    """Jeder Knopf, bei den Handbeispielen gesperrte (Neue Instanz) in der Zufallsinstanz-Fassung der App."""
    base = _fresh_app()
    labels = [(b.label, b.disabled) for b in base.button]
    assert labels, "keine Buttons gefunden"
    for index, (label, disabled) in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _random_instance_app() if disabled else _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def _random_instance_app() -> AppTest:
    """n, m, Kapazität und Zufalls-Seed sind bei den Handbeispielen gesperrt (AppTest darf gesperrte Regler nicht setzen): erst eine Zufallsinstanz wählen."""
    at = _fresh_app()
    at.sidebar.selectbox(key="inst_select").select("Zufall Typ C").run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _random_instance_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _random_instance_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def _all_options(widget):
    return list(widget.options)


def test_every_option_of_every_choice_widget_runs_without_exception():
    """Jede Auswahl (Instanz, Relaxation, Preisvektor, Raster, Größenreihe, Typ der Unzulässigkeitssuche): ein Lauf je Option, ohne Ausnahme."""
    at = _fresh_app()
    for key in ("inst_select",):
        for opt in _all_options(at.sidebar.selectbox(key=key)):
            at.sidebar.selectbox(key=key).select(opt).run(timeout=TIMEOUT)
            assert not at.exception, (key, opt, [str(e) for e in at.exception])
    at = _fresh_app()
    for kind in ("selectbox", "radio"):
        for w in list(getattr(at.main, kind)):
            if not w.key:
                continue
            for opt in _all_options(w):
                getattr(at.main, kind)(key=w.key).set_value(opt).run(timeout=TIMEOUT)
                assert not at.exception, (w.key, opt, [str(e) for e in at.exception])


def test_manual_prices_with_wrong_and_right_count():
    at = _fresh_app()
    at.radio(key="price_mode").set_value("Von Hand").run(timeout=TIMEOUT)
    assert not at.exception
    at.text_input(key="price_text").set_value("1, 8, 2, 9").run(timeout=TIMEOUT)
    assert not at.exception
    assert any("Von Hand" == r.value for r in at.radio) and not any("Bitte 4 Zahlen" in i.value for i in at.info)
    at.text_input(key="price_text").set_value("1, x, 2").run(timeout=TIMEOUT)
    assert not at.exception and any("Bitte 4 Zahlen" in i.value for i in at.info)


def test_the_random_instance_with_extreme_regulators_runs():
    at = _fresh_app()
    at.sidebar.selectbox(key="inst_select").select("Zufall Typ D").run(timeout=TIMEOUT)
    for n, m, kappa in ((4, 2, 80), (20, 5, 80), (20, 5, 120), (4, 5, 120)):
        at.sidebar.slider(key="n_slider").set_value(n)
        at.sidebar.slider(key="m_slider").set_value(m)
        at.sidebar.slider(key="kappa_slider").set_value(kappa).run(timeout=TIMEOUT)
        assert not at.exception, (n, m, kappa, [str(e) for e in at.exception])


def test_every_number_input_at_its_min_and_max_does_not_raise():
    at = _random_instance_app()
    keys = [w.key for w in at.number_input]
    assert {"seed_input", "e6_seed"} <= set(keys)
    for key in keys:
        for edge in ("min", "max"):
            at = _random_instance_app()
            w = at.number_input(key=key)
            if w.disabled:
                continue
            w.set_value(int(w.min) if edge == "min" else int(w.max)).run(timeout=TIMEOUT)
            assert not at.exception, (key, edge, [str(e) for e in at.exception])


def test_the_infeasible_search_button_finds_an_instance_without_integer_plan():
    at = _fresh_app()
    at.button(key="e6_search").click().run(timeout=TIMEOUT)
    assert not at.exception
    assert any("Kein ganzzahliger Plan existiert" in w.value for w in at.warning)
