"""Visualize stationary acoustic event designs without simulating audio.

Plots use event IDs and the reusable source-position coordinates. They do not
imply event timing, trajectories, or simultaneous sound production.

Call ``validate_events(events, catalog, sources, positions)`` before plotting
when working with externally constructed or untrusted event lists.
"""

from collections import Counter
from math import sqrt

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge
from matplotlib.ticker import MaxNLocator
import numpy as np


__all__ = ["plot_events", "plot_event_matrix", "plot_call_matrix"]


def _select_ids(
    selected: list[str] | None,
    available: list[str],
    name: str,
) -> list[str]:
    """Validate an optional ID selection, retaining the requested order."""
    if selected is None:
        return available.copy()
    if not isinstance(selected, list):
        raise TypeError(f"{name} must be a list or None")
    if not selected:
        raise ValueError(f"{name} must not be empty")
    if any(not isinstance(item, str) for item in selected):
        raise TypeError(f"{name} entries must be strings")
    if any(not item.strip() for item in selected):
        raise ValueError(f"{name} entries must be nonempty")
    if len(selected) != len(set(selected)):
        raise ValueError(f"{name} must not contain duplicates")
    missing = [item for item in selected if item not in available]
    if missing:
        raise ValueError(f"Unknown {name}: {', '.join(missing)}")
    return selected.copy()


def _filter_events_for_plot(
    events: list[dict[str, str]],
    sources: dict[str, dict[str, str]],
    positions: dict[str, tuple[float, float]],
    source_ids: list[str] | None = None,
    call_ids: list[str] | None = None,
) -> tuple[list[dict[str, str]], list[str]]:
    """Select events, using source and position dictionaries as references."""
    if not isinstance(sources, dict) or not sources:
        raise ValueError("sources must be a nonempty dictionary")
    if not isinstance(positions, dict) or not positions:
        raise ValueError("positions must be a nonempty dictionary")
    if not isinstance(events, list):
        raise TypeError("events must be a list")

    shown_sources = _select_ids(source_ids, list(sources), "source_ids")
    available_calls = list(dict.fromkeys(event["call_id"] for event in events))
    selected_calls = _select_ids(call_ids, available_calls, "call_ids") if call_ids is not None else available_calls

    source_set = set(shown_sources)
    call_set = set(selected_calls)
    selected_events = [
        event for event in events
        if event["source_id"] in source_set and event["call_id"] in call_set
    ]
    for event in selected_events:
        if event["position_id"] not in positions:
            raise ValueError(f"Unknown position_id: {event['position_id']}")
    return selected_events, shown_sources


def plot_events(
    events: list[dict[str, str]],
    sources: dict[str, dict[str, str]],
    positions: dict[str, tuple[float, float]],
    recorder_geometry: dict[str, tuple[float, float]] | None = None,
    source_ids: list[str] | None = None,
    call_ids: list[str] | None = None,
    show_position_labels: bool = True,
) -> tuple[Figure, Axes]:
    """Plot event counts on exact source positions, grouped by source.

    A circle's area is proportional to its total event count. Colored sectors
    show the share from each source. The legend lists only active sources.
    """
    selected, shown_sources = _filter_events_for_plot(
        events, sources, positions, source_ids, call_ids
    )
    counts = Counter((e["position_id"], e["source_id"]) for e in selected)

    # Keep color assignments stable across plots with different filters.
    cmap = plt.get_cmap("tab20")
    colors = {source_id: cmap(i % 20) for i, source_id in enumerate(sources)}

    fig, ax = plt.subplots(figsize=(9, 6.5))
    if recorder_geometry:
        rx, ry = zip(*recorder_geometry.values())
        ax.scatter(rx, ry, s=28, c="0.6", zorder=2)

    px, py = zip(*positions.values())
    ax.scatter(px, py, s=22, facecolors="none", edgecolors="0.65", zorder=3)

    coords = list(positions.values())
    if recorder_geometry:
        coords.extend(recorder_geometry.values())
    extent = max(
        max(x for x, _ in coords) - min(x for x, _ in coords),
        max(y for _, y in coords) - min(y for _, y in coords),
        1.0,
    )
    base_radius = 0.013 * extent

    for position_id, (x, y) in positions.items():
        distribution = [(sid, counts[(position_id, sid)]) for sid in shown_sources]
        total = sum(n for _, n in distribution)
        if total:
            radius = base_radius * sqrt(total)
            angle = 90.0
            for source_id, n in distribution:
                if not n:
                    continue
                sweep = 360.0 * n / total
                ax.add_patch(Wedge(
                    (x, y), radius, angle, angle + sweep,
                    facecolor=colors[source_id], edgecolor="white",
                    linewidth=0.6, zorder=4,
                ))
                angle += sweep
        if show_position_labels:
            ax.annotate(
                position_id, (x, y), xytext=(4, -11),
                textcoords="offset points", fontsize=7.5, color="0.35",
                zorder=6,
            )

    active_sources = [
        sid for sid in shown_sources
        if any(counts[(position_id, sid)] for position_id in positions)
    ]
    if active_sources:
        ax.legend(
            handles=[
                Line2D([], [], marker="o", linestyle="None",
                       color=colors[sid], label=sid)
                for sid in active_sources
            ],
            title="Sources", loc="upper left", bbox_to_anchor=(1.02, 1),
        )
    ax.set(
        xlabel="X (m)", ylabel="Y (m)",
        title=f"Events by source and position (n={len(selected)})",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.12)
    ax.grid(alpha=0.12, zorder=0)
    fig.tight_layout()
    return fig, ax


def _plot_count_matrix(
    matrix: np.ndarray,
    row_ids: list[str],
    position_ids: list[str],
    *,
    row_label: str,
    title: str,
    show_counts: bool = True,
    max_annotations: int = 300,
    figure_width: float = 0.55,
    width_padding: float = 3.0,
) -> tuple[Figure, Axes]:
    """Draw a consistent integer-count heatmap without changing source data."""
    fig, ax = plt.subplots(figsize=(
        max(8, figure_width * len(position_ids) + width_padding),
        max(3.5, 0.55 * len(row_ids) + 2),
    ))
    image = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(
        range(len(position_ids)), labels=position_ids, rotation=45, ha="right",
    )
    ax.set_yticks(range(len(row_ids)), labels=row_ids)
    ax.set(xlabel="Position ID", ylabel=row_label, title=title)

    if show_counts and matrix.size <= max_annotations:
        threshold = matrix.max() / 2
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = int(matrix[row, col])
                ax.text(
                    col, row, str(value), ha="center", va="center", fontsize=8,
                    color="white" if value > threshold and value > 0 else "black",
                )

    colorbar = fig.colorbar(image, ax=ax, shrink=0.85, label="Number of events")
    colorbar.locator = MaxNLocator(integer=True)
    colorbar.update_ticks()
    fig.tight_layout()
    return fig, ax


def plot_event_matrix(
    events: list[dict[str, str]],
    sources: dict[str, dict[str, str]],
    positions: dict[str, tuple[float, float]],
    source_ids: list[str] | None = None,
    call_ids: list[str] | None = None,
) -> tuple[Figure, Axes]:
    """Plot event counts by source and position, aggregating over calls."""
    selected, shown_sources = _filter_events_for_plot(
        events, sources, positions, source_ids, call_ids
    )
    position_ids = list(positions)
    counts = Counter((e["source_id"], e["position_id"]) for e in selected)
    matrix = np.array([
        [counts[(sid, pid)] for pid in position_ids] for sid in shown_sources
    ], dtype=int)
    return _plot_count_matrix(
        matrix, shown_sources, position_ids, row_label="Source ID",
        title=f"Event counts by source and position (n={len(selected)})",
    )


def plot_call_matrix(
    events: list[dict[str, str]],
    sources: dict[str, dict[str, str]],
    positions: dict[str, tuple[float, float]],
    source_id: str,
    call_ids: list[str] | None = None,
    show_counts: bool = True,
) -> tuple[Figure, Axes]:
    """Plot the number of events per call and position for one source.

    Calls are ordered by their first appearance in the event list, unless an
    explicit ``call_ids`` order is supplied. Counts include repetitions.
    """
    selected, _ = _filter_events_for_plot(
        events, sources, positions, source_ids=[source_id]
    )
    available_calls = list(dict.fromkeys(e["call_id"] for e in selected))
    selected_calls = _select_ids(call_ids, available_calls, "call_ids")
    if not selected_calls:
        raise ValueError(f"Source {source_id} has no events to display")

    position_ids = list(positions)
    counts = Counter((e["call_id"], e["position_id"]) for e in selected)
    matrix = np.array([
        [counts[(call_id, position_id)] for position_id in position_ids]
        for call_id in selected_calls
    ], dtype=int)
    return _plot_count_matrix(
        matrix, selected_calls, position_ids, row_label="Call ID",
        title=f"Calls by position — {source_id} (n={int(matrix.sum())})",
        show_counts=show_counts,
    )
