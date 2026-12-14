# Wann Lagrange mehr als die LP bringt – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-integralitaet-demo.streamlit.app/)** (Adresse `sebastianhanisch-integralitaet-demo`)

Repository: `github.com/sebastianhanisch-net/integralitaet-demo`. Stück der Linie **lagrange-zerlegung** in der „Konzepte“-Reihe der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Die Demo untersucht die **Ganzzahligkeitseigenschaft (Integrality Property)** eines Lagrange-Teilproblems an einer Aufgabe, die man in der Disposition kennt: Fahrten werden auf Fahrzeuge verteilt (verallgemeinerte Zuordnung, GAP; erfundene Daten, ein Anwendungsbeispiel, keine Beratung).
Die anderen Stücke der Linie (Schranke, Heuristik, Zerlegung) sind eigene Demos; sie sind hier nur benannt, nicht verlinkt.
**Nicht zu verwechseln mit `lagrange-kkt-demo`:** Dort geht es um Lagrange-Multiplikatoren und KKT-Bedingungen der nichtlinearen Optimierung, hier um die Lagrange-Relaxation ganzzahliger Programme.

## Warum dieses Problem

Eine Lagrange-Relaxation bestraft eine Nebenbedingung mit Preisen und löst den Rest als Teilproblem; der beste Preis liefert eine untere Schranke, das **Lagrange-Dual**. Hat das Teilproblem die Ganzzahligkeitseigenschaft, ist diese Schranke **nicht besser als die LP-Relaxation** (sie endet exakt dort). Hat es sie nicht, ist sie **mindestens so gut**, und die Frage ist, **wie viel** besser, und ob überhaupt.
Dieselbe Aufgabe lässt sich auf zwei Arten relaxieren: A bestraft „jeder Auftrag genau einmal“ (Teilproblem: ein Rucksack je Fahrzeug, ohne die Eigenschaft), B bestraft „Kapazität je Fahrzeug“ (Teilproblem: billigstes Fahrzeug je Auftrag, mit der Eigenschaft). Die Demo rechnet beide exakt und zeigt, wo A über der LP liegt, wie viel von der LP-Lücke es schließt, wie sich das mit der Größe ändert und an welchem Beispiel es nichts bringt.

## Modell

* GAP (Minimierung): n Aufträge, m Maschinen (Fahrzeuge), Kosten c_ij, Verbrauch a_ij (Stunden), Kapazität b_i; jeder Auftrag genau einmal, je Maschine Summe der Verbräuche höchstens b_i; alles ganze Zahlen. Vollständige Formeln mit Symboltabelle im Expander „📐 Mathematische Formulierung“ der App.
* **Familie** (einheitlich für die Linie, nach ZUSCHNITT §8.2 der Planung; **aus dem Gedächtnis nachgebaut, nicht an OR-Library-Dateien geprüft**): Typ C: a_ij gleichverteilt auf 5 bis 25, c_ij unabhängig gleichverteilt auf 10 bis 50. Typ D: a_ij gleichverteilt auf 1 bis 100, c_ij = 111 − a_ij + u mit u gleichverteilt auf −10 bis 10 (Kosten und Verbrauch gegenläufig). Kapazität b_i = ⌊κ · Σ_j a_ij ÷ m⌋ in ganzen Zahlen; der Regler heißt „Kapazität in % der mittleren Last“ (größer = lockerer; 80 bis 120).
* **Dual A** = LP über der konvexen Hülle der zulässigen Maschinenmengen, geschnitten mit den **relaxierten** (dualisierten) Zuordnungsbedingungen (Geoffrion 1974; Lesestufe K/S, nicht im Volltext gelesen, vor Veröffentlichung am Original prüfen). **Dual B** = LP (LP-Dualität); die Messung prüft nur den Code.
* Exakte Werte: D_A per Spaltengenerierung mit Wentges-Glättung und Start λ_j = min_i c_ij (die Wirkung von Glättung und Start ist **einzeln nicht getrennt gemessen**); D_B per LP im Multiplikatorraum; Optimum per `scipy.optimize.milp` (HiGHS) mit `mip_rel_gap = 0`, nur Status „optimal“ gilt als bewiesen; Zweitbeweis per CP-SAT (OR-Tools, nur in Tests und Messwerkzeugen). Eine leere Hülle (kein Mengen-Mix deckt jeden Auftrag genau einmal) wird als D_A = +∞ gemeldet.
* Geschlossener Anteil = (D_A − LP) ÷ (IP − LP), nur für Instanzen mit IP − LP > 10⁻⁶. Dual-Werte und LP dürfen aufgerundet werden, weil die Kosten ganzzahlig sind; beide Fassungen werden gezählt. „Dual trifft das Optimum“ heißt: der **Wert** ist gleich dem ganzzahligen Optimum, nicht, dass das Dual eine zulässige Lösung liefert.

## Methodik

* **Experiment 1 „Zwei Preise für dieselbe Aufgabe“:** Subgradientenverfahren (Polyak-Schritt mit dem exakten Dual-Wert als Bezugswert, γ = 1; nur zum Anzeigen des Wegs) für A und B einzeln; Linien für LP, exaktes D_A, Optimum. Der Weg hängt auch von Schrittregel, Startpunkt und der Form der jeweiligen Funktion ab; belastbar sind nur die exakten Werte D_A und D_B, nicht die Wege.
* **Experiment 2 „Das Teilproblem prüfen“:** Rucksack je Maschine gegen seine LP-Relaxation an wählbaren Preisen (Zufall, LP-Preise u*, beste Preise λ*, von Hand); Schalter „Rucksack durch seine LP ersetzen“ (an den Preisen u* der LP wird das Dual dann gleich der LP); Zählung über viele Preisvektoren (eingefroren).
* **Experiment 3 „Das Raster“:** eingefroren, Typ × Kapazität × m bei n = 20, Verteilung des geschlossenen Anteils.
* **Experiment 4 „Die Größe n“:** eingefroren, n = 10, 20, 40, 80 bei m = 3 und m = 5, relative und absolute Lücken, Anteil; zweiter Reiter: Blockfamilie mit zwei koppelnden Grenzen als Gegenfall (Shapley-Folkman-Schranke nach Udell und Boyd, Comput. Optim. Appl. 2016, Lesestufe K, am Original prüfen).
* **Experiment 5 „Die benannte Falle“:** „Lagrange ist in jeder Instanz mit LP-Lücke besser“; Gegenbeispiel G2 live mit Zertifikaten in Bruchrechnung; Zählungen aus den Tabellen und aus den winzigen Familien.
* **Experiment 6 „Unzulässigkeit erkennen“:** LP zulässig, kein ganzzahliger Plan, Hülle leer (D_A = +∞); eine Beobachtung dieser Familien, die Umkehrung ist nicht gezeigt.
* **Eingefroren** werden die teuren Raster (`ing_tables.json`, je Instanz eine Zeile; Erzeuger `tools/ing_make_tables.py`, `--check` rechnet Stichproben neu). Live gerechnet wird, was unter etwa zwei Sekunden bleibt (n ≤ 20).

## Befunde (gemessen, keine Behauptungen)

Zähleinheit: Instanzen. Alle Zahlen stammen aus den eingefrorenen Zeilen oder aus Live-Rechnungen und werden in `tests/test_claims.py` neu bestimmt. Es sind Beobachtungen dieser erfundenen Familien in den gemessenen Zellen, keine Sätze.

| Frage | Befund | Test |
|---|---|---|
| Liegt D_A über der LP? (Raster n = 20, 640 Instanzen, alle bewiesen) | LP-Lücke in 622, D_A > LP in allen 622; bei 18 Instanzen (alle Typ C, m = 3: 1 bei Kapazität 100 %, 17 bei 120 %) gibt es keine LP-Lücke | `test_raster_counts_over_all_640_instances`, `test_raster_exceptions_without_lp_gap_are_the_named_ones` |
| Wie oft trifft D_A das Optimum? (Raster) | Wert gleich dem Optimum in 228 von 640 (Typ C 211 von 320, Typ D 17 von 320); aufgerundet ⌈D_A⌉ = Optimum in 254, ⌈LP⌉ = Optimum in 40 | `test_raster_counts_...`, `test_raster_by_type` |
| Wie viel der LP-Lücke schließt A? (Raster) | im Mittel 85,9 %, Median 88,4 %, kleinster 45,6 %; Typ C Mittel 93,8 % (Median 100 %), Typ D Mittel 78,4 % (Median 78,0 %); Typ D trifft das Optimum in keiner Zelle in mehr als 4 von 40 Instanzen | `test_raster_by_type`, `test_raster_typ_d_is_seldom_closed_at_every_capacity` |
| Raster (n = 20) und Größenreihe (n = 10, 20, 40, 80) zusammen (1.152 Instanzen, davon 640 aus dem Raster: 1.120 bewiesen, 3 bewiesen unzulässig, 29 nicht bewiesen, alle 29 Typ D) | LP-Lücke in 1.094, D_A > LP in allen 1.094; Wert gleich dem Optimum in 404; Anteil im Mittel 85,1 %, kleinster 29,6 % (Typ D, Kapazität 100 %, m = 3, n = 80) | `test_size_series_totals` |
| Größe n, m = 3 (Typ und Kapazität gemischt; n = 10, 20, 40, 80) | relative LP-Lücke 6,824, 2,113, 0,667, 0,197 %; relative Lagrange-Lücke 0,801, 0,431, 0,144, 0,050 %; geschlossener Anteil 88,8, 81,3, 78,8, 74,2 % (in 3 von 3 Schritten sinkend); absolute Lagrange-Lücke 4,02, 3,98, 2,58, 1,74; D_A = Optimum in 34 von 78, 27 von 80, 22 von 80, 21 von 79 (n = 10: 2 unzulässig, n = 80: 1 nicht bewiesen) | `test_m3_series_mixed_types_and_capacities` |
| Sinkt der Anteil in jeder Zelle? | Nein: m = 3, Typ C, Kapazität 100 %: 94,7, 95,2, 92,0, 94,9 % (sinkt in 1 von 3 Schritten); Typ D, Kapazität 100 %: 85,3, 70,6, 71,9, 59,3 % (2 von 3). Typ C und Typ D getrennt (m = 3) und Kapazität 80 % sinken in 3 von 3 Schritten | `test_the_share_does_not_fall_in_every_cell_named_exceptions`, `test_m3_types_separately` |
| m = 5 | Typ C (alle bewiesen): relative LP-Lücke 13,236 → 0,475 %, Lagrange-Lücke 0,438 → 0,072 %, Anteil 97,2 → 88,4 %. Typ D: bei n = 80 nur 2 von 24 bewiesen (Zeitgrenze 30 s), die gemischte Reihe für m = 5 ist darum nicht über gleich besetzte Mengen gebildet und erlaubt keine Aussage über n (die App warnt) | `test_m5_typ_c_is_complete_and_typ_d_is_not`, `test_m5_mixed_series_is_flagged_as_not_comparable` |
| Rucksack ohne Ganzzahligkeitseigenschaft (Experiment 2; n = 20, m = 3, Kapazität 90 %, 20 Instanzen × 25 Preisvektoren × 3 Maschinen) | LP-Schranke über dem ganzzahligen Wert in 1.377 von 1.500 Rucksäcken (Typ C, 91,8 %) und 1.477 von 1.500 (Typ D, 98,5 %); mittlerer Aufschlag in diesen: 2,83 % und 5,35 %. Teilproblem B: 0 von 500 Preisvektoren je Typ mit nicht ganzzahliger LP-Ecke oder abweichendem Wert | `test_subproblem_counts` |
| Mechanismus (Experiment 2) | An den Preisen u* der LP ist das Dual mit LP-Rucksack in 20 von 20 Instanzen gleich der LP; mit ganzzahligem Rucksack liegt L_A(u*) über der LP in 12 von 20 (Typ C) und 19 von 20 (Typ D) | `test_subproblem_counts` |
| Gegenfall Blöcke (n = 5, 10, 20, 40, 80 Blöcke, 40 Instanzen je Größe) | geschlossener Anteil 55,0, 74,5, 93,1, 97,4, 99,2 % (steigt in jedem Schritt), relative Lagrange-Lücke 1,403 → 0,018 %, relative LP-Lücke 3,43, 2,43, 2,53, 2,25, 2,21 %; höchstens 2 gebrochene Blöcke (2 Kopplungen) | `test_block_family_counts` |
| Gegenbeispiel-Suche (Experiment 5) | Familie 1 (10.000 Instanzen, 4.089 mit LP-Lücke): D_A > LP in allen 4.089. Familie 2 (13.500 Instanzen, 3.225 mit LP-Lücke): in 3.224; die eine Ausnahme ist G2 (Zufalls-Seed 9 952 094, Optimum 29, LP = D_A = D_B = 25). Familie 2 wurde nach dem ersten Fehlversuch gezielt gewählt: keine Seltenheitsaussage | `test_tiny_family_search_counts_and_the_one_counterexample`, `test_the_counterexample_seed_rebuilds_the_handbook_instance_g2` |
| Unzulässigkeit (Experiment 6) | 3 von 1.152 Instanzen (alle Typ C, n = 10, Kapazität 80 %; m = 3: 2, m = 5: 1) haben zulässige LP und unzulässiges IP; in allen 3 ist die Hülle leer (D_A = +∞). In den Tabellen gibt es keine leere Hülle bei zulässigem IP; die Umkehrung „unzulässig ⇒ leer“ ist nicht gezeigt | `test_infeasible_instances_have_a_lp_and_an_empty_hull` |
| D_B = LP | in allen 1.152 Tabellenzeilen gleich (Werte mit 9 Nachkommastellen gespeichert); das prüft den Code, die Gleichheit selbst ist LP-Dualität | `test_dB_equals_lp_in_every_table_row_to_the_stored_digits` |
| Handbeispiele | H1: LP 15,5, D_A 17,5, D_B 15,5, Optimum 20 (geschlossener Anteil 4/9, ⌈D_A⌉ = 18); G2: LP = D_A = D_B = 25, Optimum 29; G3: LP 11,5, D_A = Optimum = 12; G4 (Kapazitäten 7 und 8): LP = Optimum = 15 | `tests/test_algorithm.py`, `test_preset_help_numbers_match_the_handbook_values` |

Gegenüber der Planung geändert (Gegenlesen, `BAU-02.md`): Das Dual A liegt über der LP **nicht in jeder Instanz mit LP-Lücke zwingend** (Gegenbeispiel G2). Der geschlossene Anteil **sinkt** bei GAP mit n (im Mittel, nicht in jeder Zelle), bei der Blockfamilie **steigt** er. Die LP-Lücke fällt bei GAP mit n, bei den Blöcken bleibt sie zwischen 2,2 und 3,4 % und fällt ab 10 Blöcken nicht weiter. Die Familie ist die einheitliche der Linie (Typ C und D), die ältere Definition der Planung ist ersetzt und alles neu gemessen.

## Ehrliche Grenzen

* **Eine Familie ist die Welt.** Alle Zahlen gelten für die erfundenen GAP-Familien Typ C und D (aus dem Gedächtnis nachgebaut) bei den gemessenen Zellen. Kapazitiertes Standortproblem, Set Cover, Rundreise, Bündel- und Surrogat-Dual sind **nicht gerechnet**; „nicht gemessen“ heißt nicht „kein Fall“. Der Nachbar `kapazitierte-standortplanung-demo` nennt für das kapazitierte Standortproblem: „bei 500 % nur in 8 von 20 Netzen über der LP“ (Zitat seiner README, hier nicht nachgerechnet).
* **Die Gegenbeispiel-Suche ist klein** und wurde nacheinander in zwei Familien geführt (die zweite gezielt, nachdem die erste keinen Treffer brachte): daraus folgt keine Seltenheitsaussage.
* **Das Subgradientenverfahren** mit exaktem Bezugswert ist kein einsetzbares Verfahren; es zeigt einen Weg zum bekannten Ziel.
* **Wege über das klassische Dual hinaus** (Surrogat-Dual, semi-Lagrange, erweiterte Lagrange-Funktion; Lesestufe S, nur Titel und Kurzfassungen) sind benannt und **nicht gemessen**; für das Surrogat-Dual siehe `rucksack-mehrdimensional-demo`.
* **Größenreihe:** m und Kapazität sind fest; die Reihe über n ist an die Größe des Optimums gekoppelt (nicht getrennt gemessen).
* **Literatur:** Geoffrion 1974 (Lesestufe K/S) und Udell/Boyd 2016, Aubin/Ekeland 1976 (K) sind nicht im Volltext gelesen; kein Anspruch auf Neuheit.
* Die Demo wurde nicht in einem Browser angesehen (nur AppTest), nicht unter Linux/Docker und nicht in der Streamlit-Cloud gemessen.

## Verifikation

* **Kern gegen Handrechnung:** die vier Handbeispiele H1, G2, G3, G4 (Werte, Zertifikate in Bruchrechnung, Rucksack, beide Lagrange-Funktionen, Subgradienten-Weg) in `tests/test_algorithm.py`; absichtlich eingebaute Fehler (verschobene Preise, geänderte Kapazität, unzulässige Menge im Zertifikat, Rucksack mit negativer Kapazität) werden gefunden.
* **Orakel gegen die Definition** (`tests/test_oracle_integralitaet.py`): Optimum durch Aufzählung aller Zuordnungen in reinem Python und durch CP-SAT, LP in unabhängig aufgebauter Matrix, D_A durch LP über alle aufgezählten zulässigen Mengen, D_B gegen die LP und gegen ein Raster von μ, Rucksack gegen alle Teilmengen, Ordnung LP ≤ D_A ≤ IP, Lagrange-Funktionen nie über ihrem Dual.
* **Randfälle:** n = 1, n = 2, Kapazität null, leere Hülle bei zulässiger LP, Gleichstände im Rucksack, Enden der Regler, größte Live-Instanz.
* **Tabellen:** Vollständigkeit, Invarianten in jeder Zeile (D_B = LP, LP ≤ D_A ≤ IP, leere Hülle nur bei unzulässigem IP), Stichprobe neu gerechnet in Bändern (`tests/test_tables.py`); `tools/ing_make_tables.py --check`.
* **Aussagen:** jede Zahl dieser README und der App wird in `tests/test_claims.py` aus den Tabellen und Live-Rechnungen neu bestimmt (Bänder, nie Laufzeit, nie letzte Binärstelle).
* **Verdikte:** `tests/test_verdicts.py` prüft jede Schwelle und jede genannte Zahl an von Hand gesetzten Werten.
* **Presets, Layout, Oberfläche:** AppTest für Standardlauf, jedes Preset, jede Auswahl, Enden der Regler, Suchknopf; Schnellstart oben in der Seitenleiste, fester Kopf, aktives Preset hervorgehoben (`tests/test_layout.py`); Footer-Test; Laufzeit-Importe (`tests/test_runtime_imports.py`).
* **Selbstständigkeit:** `ing_rng.py` ist eine Byte-Kopie der Vorlage mit Kopiertest (Hash); die Demo importiert nichts aus anderen Demos.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Kopf, Ergebnis, sechs Experimente, Grenzen, Formeln |
| `ing_scenario.py` | Instanzen: Familien Typ C und D, Handbeispiele H1, G2, G3, G4 |
| `ing_knapsack.py` | Rucksack je Maschine (ganzzahlig per DP, LP-Schranke nach Dantzig) |
| `ing_exact.py` | LP, Optimum (milp mit `mip_rel_gap = 0`), Aufzählung |
| `ing_dual.py` | Lagrange-Funktionen A und B, D_B (LP), D_A (Spaltengenerierung mit Glättung) |
| `ing_enum.py` | D_A durch Aufzählung der zulässigen Mengen (Prüfer, n ≤ 16) |
| `ing_certificate.py` | Zertifikate in Bruchrechnung für die Handbeispiele |
| `ing_subgrad.py` | Subgradientenverfahren (Polyak, exakter Bezugswert) |
| `ing_blocks.py` | Gegenfamilie: Blöcke mit zwei koppelnden Grenzen |
| `ing_search.py` | winzige Familien für die Gegenbeispiel-Suche |
| `ing_tables.py`, `ing_tables.json` | eingefrorene Zeilen und ihre Auswertung |
| `ing_constants.py` | Regler-Grenzen, Raster der Tabellen, Farben, Presets |
| `ing_evaluation.py` | Kennzahlen und Verdikt-Funktionen |
| `ing_layout.py` | fester Kopf (Stylesheet) |
| `ing_presets.py` | Permalink, Presets (Schnellstart oben, aktives Preset hervorgehoben), Zufalls-Seed-Knopf |
| `ing_rng.py` | SplitMix64 (Byte-Kopie der Vorlage) |
| `ing_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `tools/ing_make_tables.py`, `tools/ing_measure.py` | Erzeuger und Prüfer der Tabellen (nutzen OR-Tools als Zweitbeweis) |
| `requirements.txt` | Laufzeit: streamlit, numpy, scipy, pandas, plotly |
| `requirements-dev.txt` | Laufzeit plus pytest und OR-Tools (nur Tests und Werkzeuge) |
| `tests/` | 130 Tests: Handbeispiele und Zertifikate, Orakel, Randfälle, Tabellen, Zahlen (`test_claims.py`), Verdikte, Presets, Layout, App, Footer, Kopiertest, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* Surrogat-Dual, semi-Lagrange, erweiterte Lagrange-Funktion, Bündelverfahren: benannt, nicht gerechnet.
* Weitere Modelle (kapazitiertes Standortproblem, Set Cover, Rundreise): nicht gerechnet.
* Echte Instanzen aus der OR-Library: die Familie ist nachgebaut, nicht an den Dateien geprüft.
* Kein Expander „In einfachen Worten“ (es gibt keine Erklärseite).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy (HiGHS).

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
