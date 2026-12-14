"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import math

import plotly.graph_objects as go

import ing_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_paths(ex, paths):
    """Beste Schranke über den Auswertungen (Zähleinheit: Auswertungen von L) für A und B; waagerechte Linien: LP, D_A, Optimum."""
    fig = go.Figure()
    longest = max([len(p["L"]) for p in paths.values()] + [2])
    x_end = longest
    if "A" in paths:
        p = paths["A"]
        xs = list(range(1, len(p["L"]) + 1))
        fig.add_trace(go.Scatter(x=xs, y=p["L"], mode="lines", line=dict(color=C.COLOR_A, width=1, dash="dot"), name="L_A(λ) je Auswertung", opacity=0.6,
                                 hovertemplate="Auswertung %{x}: %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=xs, y=p["best"], mode="lines", line=dict(color=C.COLOR_A, width=3), name="bestes L_A bisher",
                                 hovertemplate="Auswertung %{x}: %{y:.3f}<extra></extra>"))
    if "B" in paths:
        p = paths["B"]
        xs = list(range(1, len(p["L"]) + 1))
        fig.add_trace(go.Scatter(x=xs, y=p["L"], mode="lines", line=dict(color=C.COLOR_B, width=1, dash="dot"), name="L_B(μ) je Auswertung", opacity=0.6,
                                 hovertemplate="Auswertung %{x}: %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=xs, y=p["best"], mode="lines", line=dict(color=C.COLOR_B, width=3), name="bestes L_B bisher",
                                 hovertemplate="Auswertung %{x}: %{y:.3f}<extra></extra>"))
    lines = []
    if ex.lp is not None:
        lines.append(("LP", ex.lp, C.COLOR_LP, "solid"))
    if not ex.dA_empty and math.isfinite(ex.dA):
        lines.append(("D_A (exakt)", ex.dA, C.COLOR_A, "dash"))
    if ex.ip is not None and ex.ip_state == "optimal":
        lines.append(("Optimum (IP)", ex.ip, C.COLOR_IP, "dash"))
    for name, y, color, dash in lines:
        fig.add_trace(go.Scatter(x=[1, x_end], y=[y, y], mode="lines", line=dict(color=color, width=2, dash=dash), name=name, hovertemplate=name + ": %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="Auswertungen von L")
    fig.update_yaxes(title_text="Schranke (untere, Kosten)")
    return _base(fig)


def build_subproblem(rows):
    """Rucksack je Maschine: ganzzahliger Wert gegen LP-Schranke (die LP-Schranke liegt nie darunter)."""
    names = [f"Maschine {r['machine']}" for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=[r["int"] for r in rows], name="ganzzahliger Rucksack", marker_color=C.COLOR_A, hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Bar(x=names, y=[r["lpb"] for r in rows], name="LP-Schranke des Rucksacks", marker_color=C.COLOR_LP, hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Wert des Rucksacks (Gewinn)")
    return _base(fig, 320)


def build_histogram(bins):
    """Verteilung des geschlossenen Anteils (Zähleinheit: Instanzen mit LP-Lücke)."""
    fig = go.Figure(go.Bar(x=[b[0] for b in bins], y=[b[1] for b in bins], marker_color=C.COLOR_A, hovertemplate="%{x} %: %{y} Instanzen<extra></extra>"))
    fig.update_xaxes(title_text="geschlossener Anteil der LP-Lücke (%)", type="category")
    fig.update_yaxes(title_text="Instanzen")
    return _base(fig, 320)


def build_size(series):
    """Relative Lücken über n (logarithmische Achse) und geschlossener Anteil. series: Liste dict(n, st)."""
    usable = [s for s in series if s["st"]["proven"] > 0]
    xs = [s["n"] for s in usable]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[s["st"]["rel_lp_gap"] for s in usable], mode="lines+markers", line=dict(color=C.COLOR_LP, width=3), name="relative LP-Lücke (%)",
                             hovertemplate="n = %{x}: %{y:.3f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[s["st"]["rel_lag_gap"] for s in usable], mode="lines+markers", line=dict(color=C.COLOR_A, width=3), name="relative Lagrange-Lücke (D_A) (%)",
                             hovertemplate="n = %{x}: %{y:.3f} %<extra></extra>"))
    fig.update_xaxes(title_text="Aufträge n", type="category")
    fig.update_yaxes(title_text="relative Lücke (% des Optimums, logarithmisch)", type="log")
    return _base(fig, 340)


def build_share(series, color=None):
    """Geschlossener Anteil der LP-Lücke über n (Mittel über Instanzen mit LP-Lücke)."""
    usable = [s for s in series if s["st"]["share_mean"] is not None]
    xs = [s["n"] for s in usable]
    fig = go.Figure(go.Scatter(x=xs, y=[s["st"]["share_mean"] for s in usable], mode="lines+markers", line=dict(color=color or C.COLOR_A, width=3), name="geschlossener Anteil (%)",
                               hovertemplate="n = %{x}: %{y:.1f} %<extra></extra>"))
    fig.update_xaxes(title_text="Aufträge n bzw. Blöcke", type="category")
    fig.update_yaxes(title_text="geschlossener Anteil (%)", range=[0, 105])
    return _base(fig, 300)
