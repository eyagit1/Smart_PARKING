"""Plotly charts of the statistics page."""

from __future__ import annotations

import plotly.graph_objects as go

from src.parking.analysis import Report

BLUE, ORANGE = "#257de0", "#f47230"  # colour-blind safe pair
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(figure: go.Figure, x_title: str, y_title: str = "", height: int = 300) -> go.Figure:
    figure.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=INK), legend=dict(orientation="h", y=1.12, x=0), hoverlabel=dict(bgcolor="white"),
    )
    axis = dict(title_font_color=MUTED, tickfont_color=MUTED, zeroline=False)
    figure.update_xaxes(title=x_title, showgrid=False, **axis)
    figure.update_yaxes(title=y_title, gridcolor=GRID, **axis)
    return figure


def occupancy_chart(report: Report) -> go.Figure:
    """Occupied spaces over time, with the capacity as a reference."""
    times = [t for t, _ in report.samples] + [report.duration_seconds]
    counts = [c for _, c in report.samples]
    figure = go.Figure(go.Scatter(
        x=times, y=counts + counts[-1:], mode="lines", line=dict(color=BLUE, width=2, shape="hv"),
        hovertemplate="%{x:.0f} s : %{y} place(s) occupée(s)<extra></extra>",
    ))
    capacity = len(report.space_ids)
    figure.add_hline(y=capacity, line=dict(color=MUTED, width=1, dash="dot"),
                     annotation_text=f"Capacité : {capacity}", annotation_font_color=MUTED)
    figure.update_yaxes(range=[0, capacity * 1.15 + 0.2], dtick=max(1, capacity // 6))
    figure.update_layout(hovermode="x")
    return _style(figure, "Temps (s)", "Places occupées")


def flow_chart(report: Report) -> go.Figure:
    """Cumulative entries and exits."""
    figure, highest = go.Figure(), 1
    for kind, name, colour in (("entry", "Entrées", BLUE), ("exit", "Sorties", ORANGE)):
        times = sorted(e.timestamp_seconds for e in report.events if e.event_type == kind)
        highest = max(highest, len(times))
        figure.add_scatter(
            x=[0, *times, report.duration_seconds], y=[*range(len(times) + 1), len(times)], name=name,
            mode="lines", line=dict(color=colour, width=2, shape="hv"),
            hovertemplate="%{y}<extra>" + name + "</extra>",
        )
    figure.update_yaxes(rangemode="tozero", dtick=max(1, highest // 5))
    figure.update_layout(hovermode="x unified")
    return _style(figure, "Temps (s)", "Total cumulé")


def timeline_chart(report: Report) -> go.Figure:
    """When each space was occupied."""
    sessions = report.sessions
    figure = go.Figure(go.Bar(
        y=[s.space_id for s in sessions], base=[s.start_seconds for s in sessions],
        x=[s.duration_seconds for s in sessions], orientation="h",
        marker=dict(color=BLUE, line=dict(color="white", width=2)), width=0.5,
        customdata=[[s.end_seconds] for s in sessions],
        hovertemplate="%{y} : de %{base:.0f} s à %{customdata[0]:.0f} s (%{x:.0f} s)<extra></extra>",
    ))
    figure.update_yaxes(type="category", categoryorder="array",
                        categoryarray=list(reversed(report.space_ids)),
                        range=[-0.5, len(report.space_ids) - 0.5])
    figure.update_xaxes(range=[0, max(report.duration_seconds, 1)])
    return _style(figure, "Temps (s)", height=120 + 28 * len(report.space_ids))
