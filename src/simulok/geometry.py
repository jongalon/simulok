"""Utilities for two-dimensional recorder geometries."""

import math
from numbers import Real

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def validate_geometry(
    geometry: dict[str, tuple[float, float]],
) -> None:
    """Validate recorder identifiers and Cartesian coordinates in meters."""
    if not isinstance(geometry, dict):
        raise TypeError("geometry must be a dictionary")

    if not geometry:
        raise ValueError("geometry must not be empty")

    positions = set()

    for recorder_id, coordinates in geometry.items():
        if not isinstance(recorder_id, str):
            raise TypeError("recorder IDs must be strings")

        if not recorder_id.strip():
            raise ValueError("recorder IDs must not be empty")

        if not isinstance(coordinates, (tuple, list)):
            raise TypeError(
                f"Coordinates for {recorder_id} must be a tuple or list"
            )

        if len(coordinates) != 2:
            raise ValueError(
                f"Coordinates for {recorder_id} must contain exactly two values"
            )

        for value in coordinates:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"Coordinates for {recorder_id} must be real numbers"
                )

            if not math.isfinite(value):
                raise ValueError(
                    f"Coordinates for {recorder_id} must be finite"
                )

        position = (float(coordinates[0]), float(coordinates[1]))

        if position in positions:
            raise ValueError(
                f"Duplicate recorder position: {position}"
            )

        positions.add(position)


def generate_grid(
    rows: int,
    cols: int,
    spacing_x: float,
    spacing_y: float,
) -> dict[str, tuple[float, float]]:
    """Generate a rectangular recorder grid with its origin at (0, 0)."""
    for name, value in (("rows", rows), ("cols", cols)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")

        if value <= 0:
            raise ValueError(f"{name} must be positive")

    for name, value in (
        ("spacing_x", spacing_x),
        ("spacing_y", spacing_y),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")

        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    geometry = {}
    id_width = max(2, len(str(rows * cols)))

    for row in range(rows):
        for col in range(cols):
            index = row * cols + col + 1
            recorder_id = f"R{index:0{id_width}d}"

            geometry[recorder_id] = (
                float(col * spacing_x),
                float(row * spacing_y),
            )

    validate_geometry(geometry)

    return geometry



def plot_geometry(
    geometry: dict[str, tuple[float, float]],
    title: str = "Recorder geometry",
    show_grid: bool = True,
    marker_size: float = 28,
    marker_color: str = "0.55",
    label_fontsize: float = 9,
    source_positions: dict[str, tuple[float, float]] | None = None,
    show_recorder_labels: bool = True,
    show_source_labels: bool = True,
    source_color: str = "tab:blue",
    source_marker_size: float | None = None,
    source_label_fontsize: float | None = None,
    compact_source_labels: bool = True,
    legend_loc: str = "outside",
) -> tuple[Figure, Axes]:
    """Plot recorder geometry and optional stationary source positions in meters.

    Source IDs remain unchanged; only their displayed labels may be shortened.
    legend_loc accepts "outside", "upper right", or "none".
    """
    from matplotlib.lines import Line2D

    validate_geometry(geometry)

    if source_positions is not None:
        from simulok.source_positions import validate_source_positions
        validate_source_positions(source_positions)

    if legend_loc not in ("outside", "upper right", "none"):
        raise ValueError(
            "legend_loc must be 'outside', 'upper right', or 'none'"
        )

    if source_marker_size is None:
        source_marker_size = marker_size * 1.5

    if source_label_fontsize is None:
        source_label_fontsize = max(6, label_fontsize - 2)

    fig, ax = plt.subplots()

    xs = []
    ys = []

    for recorder_id, (x, y) in geometry.items():
        xs.append(x)
        ys.append(y)

        ax.scatter(
            x, y,
            color=marker_color,
            s=marker_size,
            zorder=3,
        )

        if show_recorder_labels:
            ax.annotate(
                recorder_id,
                (x, y),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=label_fontsize,
                color="0.25",
            )

    if source_positions is not None:
        for position_id, (x, y) in source_positions.items():
            xs.append(x)
            ys.append(y)

            ax.scatter(
                x, y,
                color=source_color,
                marker="^",
                s=source_marker_size,
                zorder=4,
            )

            if show_source_labels:
                displayed_id = position_id

                if compact_source_labels:
                    prefix = position_id.rstrip("0123456789")
                    suffix = position_id[len(prefix):]

                    if suffix:
                        displayed_id = f"{prefix}{int(suffix)}"

                ax.annotate(
                    displayed_id,
                    (x, y),
                    xytext=(4, -9),
                    textcoords="offset points",
                    fontsize=source_label_fontsize,
                    color=source_color,
                )

        if legend_loc != "none":
            handles = [
                Line2D(
                    [], [],
                    linestyle="None",
                    marker="o",
                    color=marker_color,
                    label="Recorders",
                ),
                Line2D(
                    [], [],
                    linestyle="None",
                    marker="^",
                    color=source_color,
                    label="Source positions",
                ),
            ]

            if legend_loc == "outside":
                ax.legend(
                    handles=handles,
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1),
                    borderaxespad=0,
                )
            else:
                ax.legend(
                    handles=handles,
                    loc="upper right",
                )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    x_span = x_max - x_min
    y_span = y_max - y_min

    x_pad = max(4.0, 0.12 * x_span)
    y_pad = max(4.0, 0.08 * y_span)

    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)

    if show_grid:
        ax.grid(True, linestyle="--", alpha=0.4)
    else:
        ax.grid(False)

    fig.tight_layout()

    return fig, ax



def build_recorder_config(
    recorder_geometry: dict[str, tuple[float, float]],
    sample_rate: int | None = None,
    instrument_noise: dict | None = None,
    overrides: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Build recorder configurations with optional common recording settings.

    Without settings, preserve the original position-only interface.
    When sample_rate is supplied, all recorders receive a full configuration.
    Overrides may change sample_rate and instrument_noise, not position.
    """
    from copy import deepcopy
    from numbers import Integral

    validate_geometry(recorder_geometry)

    if sample_rate is None:
        if instrument_noise is not None or overrides is not None:
            raise ValueError("sample_rate is required when configuring recorders")
        return {
            recorder_id: {"position": (float(position[0]), float(position[1]))}
            for recorder_id, position in recorder_geometry.items()
        }

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if instrument_noise is None:
        instrument_noise = {"model": "none"}
    if instrument_noise != {"model": "none"}:
        raise ValueError("Only instrument_noise model 'none' is supported")
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise TypeError("overrides must be a dictionary")
    if set(overrides) - set(recorder_geometry):
        raise ValueError("overrides contains unknown recorder IDs")

    result = {
        recorder_id: {
            "position": (float(position[0]), float(position[1])),
            "sample_rate": int(sample_rate),
            "instrument_noise": deepcopy(instrument_noise),
        }
        for recorder_id, position in recorder_geometry.items()
    }
    for recorder_id, patch in overrides.items():
        if not isinstance(patch, dict) or not set(patch) <= {"sample_rate", "instrument_noise"}:
            raise ValueError(f"Recorder {recorder_id}: invalid overrides")
        result[recorder_id].update(deepcopy(patch))
    for recorder_id, config in result.items():
        rate = config["sample_rate"]
        if isinstance(rate, bool) or not isinstance(rate, Integral) or rate <= 0:
            raise ValueError(f"Recorder {recorder_id}: sample_rate must be positive integer")
        if config["instrument_noise"] != {"model": "none"}:
            raise ValueError(f"Recorder {recorder_id}: only instrument_noise 'none' is supported")
    return result



def extract_recorder_geometry(
    recorder_config: dict[str, dict],
) -> dict[str, tuple[float, float]]:
    """Extract and validate 2D recorder geometry from configurations.

    Additional recorder properties are ignored. The input configuration
    is not modified.
    """
    if not isinstance(recorder_config, dict):
        raise TypeError("recorder_config must be a dictionary")

    geometry = {}

    for recorder_id, config in recorder_config.items():
        if not isinstance(config, dict):
            raise TypeError(
                f"Configuration for {recorder_id} must be a dictionary"
            )

        if "position" not in config:
            raise ValueError(
                f"Missing position for recorder {recorder_id}"
            )

        geometry[recorder_id] = config["position"]

    validate_geometry(geometry)

    return {
        recorder_id: (float(position[0]), float(position[1]))
        for recorder_id, position in geometry.items()
    }
