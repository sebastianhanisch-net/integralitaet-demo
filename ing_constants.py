"""Konstanten: Regler-Grenzen, feste Annahmen, Raster der eingefrorenen Tabellen, Farben und Presets."""

# --- Regler der Seitenleiste (Zufallsinstanzen; die Handbeispiele ignorieren n, m, Kapazität und Zufalls-Seed und zeigen das mit gesperrten Reglern an)
N_MIN, N_MAX, DEFAULT_N = 4, 20, 12          # live: Aufzählung und Spaltengenerierung bleiben unter etwa 2 s (n = 20: lokal ~0,1 s; milp: kleine Instanzen < 1 s)
M_MIN, M_MAX, DEFAULT_M = 2, 5, 3
KAPPA_MIN, KAPPA_MAX, KAPPA_STEP, DEFAULT_KAPPA = 80, 120, 5, 100   # Kapazität in % der mittleren Last (größer = lockerer)
SEED_MAX, DEFAULT_SEED = 999999, 7
DEFAULT_INSTANCE = "H1"

# --- Experiment 1 (live)
SUBGRAD_MIN, SUBGRAD_MAX, DEFAULT_SUBGRAD = 10, 300, 100   # Auswertungen von L je Relaxation (Zähleinheit); 300 Auswertungen bei n = 20: lokal etwa 0,5 s
MILP_LIVE_LIMIT = 10.0                                      # Sekunden; bei Zeitgrenze meldet die App „nicht bewiesen“

# --- Experiment 2 (live)
PRICE_MODES = ("Zufallspreise", "Preise u* der LP", "Beste Preise λ* (Dual A)", "Von Hand")
DEFAULT_PRICE_SEED = 1

# --- eingefrorene Tabellen (Erzeuger tools/ing_make_tables.py; jede Zahl der App und der README kommt aus den Zeilen von ing_tables.json)
RASTER_N = 20
RASTER_M = (3, 5)
RASTER_TYPES = ("C", "D")
RASTER_KAPPA = (80, 90, 100, 120)
RASTER_REPS = 40
RASTER_SEED_BASE = 6_500_000                       # seed = base + 10000 * (100 * m + Zelle) + Wiederholung; Zelle 1..8 über (Typ, Kapazität)

SIZE_N = (10, 20, 40, 80)
SIZE_M = (3, 5)
SIZE_TYPES = ("C", "D")
SIZE_KAPPA = (80, 100)
SIZE_REPS = {3: 20, 5: 12}
SIZE_SEED_BASE = 6_200_000                         # seed = base + 10000 * (100 * m + Zelle) + Wiederholung; Zelle 1..16 über (n, Typ, Kapazität)

BLOCK_N = (5, 10, 20, 40, 80)
BLOCK_REPS = 40                                    # Zufalls-Seed 6 400 000 + 1000 * n + Wiederholung

MILP_TABLE_LIMIT = 30.0                            # Sekunden je milp-Lauf beim Erzeugen der Tabellen; nicht Bewiesenes wird gezählt und ausgeschlossen

# --- Farben
COLOR_A = "#2F6B65"       # Relaxation A (Zuordnung dualisiert)
COLOR_B = "#d95f02"       # Relaxation B (Kapazität dualisiert)
COLOR_LP = "#4c78a8"
COLOR_IP = "#444444"
COLOR_GREY = "rgba(150,150,150,0.55)"

# --- Presets: Schlüssel entsprechen SETTING_SPECS; ein Preset, das einen Regler nicht nennt, setzt dessen Standardwert
PRESETS = {
    "Lehrbeispiel H1: 4 Fahrten, 2 Fahrzeuge": {"inst": "H1"},
    "Gegenbeispiel G2: Lagrange schließt nichts": {"inst": "G2"},
    "Lücke ganz geschlossen (G3)": {"inst": "G3"},
    "Lockere Kapazität: keine LP-Lücke (G4)": {"inst": "G4"},
    "Zufallsinstanz Typ C (n = 20, m = 3)": {"inst": "Zufall Typ C", "n": 20, "m": 3, "kappa": 100, "seed": 5},
    "Zufallsinstanz Typ D (n = 20, m = 3)": {"inst": "Zufall Typ D", "n": 20, "m": 3, "kappa": 100, "seed": 0},
    "Unzulässig: leere Hülle (Typ C, n = 10, 80 %)": {"inst": "Zufall Typ C", "n": 10, "m": 3, "kappa": 80, "seed": 1},
}
PRESET_HELP = {
    "Lehrbeispiel H1: 4 Fahrten, 2 Fahrzeuge": "Von Hand nachrechenbar: LP 15,5, Dual der Zuordnung 17,5, Optimum 20; die Kapazitäts-Relaxation endet bei der LP.",
    "Gegenbeispiel G2: Lagrange schließt nichts": "5 Fahrten, 2 Fahrzeuge: LP-Lücke 4, aber das Dual der Zuordnung liegt nicht über der LP. Ein Fall ohne Effekt.",
    "Lücke ganz geschlossen (G3)": "4 Fahrten, 2 Fahrzeuge: das Dual der Zuordnung trifft das Optimum 12; die LP liegt bei 11,5.",
    "Lockere Kapazität: keine LP-Lücke (G4)": "Das Lehrbeispiel mit Kapazitäten 7 und 8: LP und Optimum fallen zusammen, es gibt nichts zu schließen. Ein Fall ohne Effekt.",
    "Zufallsinstanz Typ C (n = 20, m = 3)": "Erfundene Zufallsdaten, Kosten und Verbrauch unabhängig; Kapazität 100 % der mittleren Last.",
    "Zufallsinstanz Typ D (n = 20, m = 3)": "Erfundene Zufallsdaten, Kosten und Verbrauch gegenläufig (schwerere Aufträge sind billiger); Kapazität 100 % der mittleren Last.",
    "Unzulässig: leere Hülle (Typ C, n = 10, 80 %)": "Die LP ist zulässig, kein ganzzahliger Plan existiert; das Dual der Zuordnung ist +∞.",
}
