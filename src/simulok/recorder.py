"""Idealized recorders and helpers for building two-dimensional arrays."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math

from simulok._validation import (
    finite_real,
    integer_at_least,
    portable_id,
    position_2d,
    positive_real,
)
from simulok.collection import _name_key
from simulok.geometry import generate_grid


@dataclass(frozen=True)
class Recorder:
    """One fixed omnidirectional recorder with an optional assigned ID."""

    position: tuple[float, float]
    recorder_id: str | None = None
    orientation_deg: float = 0.0
    gain_db: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "position", position_2d("recorder position", self.position))
        if self.recorder_id is not None:
            portable_id("recorder_id", self.recorder_id)
        orientation = finite_real("orientation_deg", self.orientation_deg)
        gain = finite_real("gain_db", self.gain_db)
        try:
            factor = 10.0 ** (gain / 20.0)
        except OverflowError as error:
            raise ValueError("gain_db must map to a finite positive amplitude factor") from error
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("gain_db must map to a finite positive amplitude factor")
        object.__setattr__(self, "orientation_deg", orientation)
        object.__setattr__(self, "gain_db", gain)


def _recorder_keys(recorders):
    if not recorders:
        raise ValueError("A scenario or array requires at least one recorder")
    keys = set()
    for recorder in recorders:
        if not isinstance(recorder, Recorder):
            raise TypeError("recorders must contain Recorder objects")
        if recorder.recorder_id is None:
            continue
        key = _name_key(recorder.recorder_id)
        if key in keys:
            raise ValueError(f"Duplicate recorder_id: {recorder.recorder_id!r}")
        keys.add(key)
    return keys


def _assign_recorder_ids(recorders):
    recorders = list(recorders)
    keys = _recorder_keys(recorders)
    index = 1
    for position, recorder in enumerate(recorders):
        if recorder.recorder_id is not None:
            continue
        while _name_key(f"R{index:02d}") in keys:
            index += 1
        recorders[position] = replace(recorder, recorder_id=f"R{index:02d}")
        index += 1
    return recorders


def recorders_from_coordinates(coordinates, *, orientation_deg=0.0, gain_db=0.0):
    """Build a list from coordinates or a mapping of recorder IDs to coordinates."""
    if isinstance(coordinates, Mapping):
        recorders = [
            Recorder(position, recorder_id, orientation_deg, gain_db)
            for recorder_id, position in coordinates.items()
        ]
    else:
        recorders = [
            Recorder(position, orientation_deg=orientation_deg, gain_db=gain_db)
            for position in coordinates
        ]
    return _assign_recorder_ids(recorders)


def linear_array(
    count, spacing_m, *, origin=(0, 0), angle_deg=0.0, orientation_deg=0.0, gain_db=0.0,
):
    """Start a line at origin and place recorders at equal spacing along its angle."""
    count = integer_at_least("count", count, 1)
    spacing = positive_real("spacing_m", spacing_m)
    x, y = position_2d("origin", origin)
    angle = math.radians(finite_real("angle_deg", angle_deg))
    dx, dy = spacing * math.cos(angle), spacing * math.sin(angle)
    return recorders_from_coordinates(
        ((x + index * dx, y + index * dy) for index in range(count)),
        orientation_deg=orientation_deg, gain_db=gain_db,
    )


def circular_array(
    count, radius_m, *, center=(0, 0), start_angle_deg=0.0, orientation_deg=0.0, gain_db=0.0,
):
    """Place recorders counterclockwise around the center at a common radius."""
    count = integer_at_least("count", count, 1)
    radius = positive_real("radius_m", radius_m)
    x, y = position_2d("center", center)
    start = math.radians(finite_real("start_angle_deg", start_angle_deg))
    angles = (start + math.tau * index / count for index in range(count))
    return recorders_from_coordinates(
        ((x + radius * math.cos(angle), y + radius * math.sin(angle)) for angle in angles),
        orientation_deg=orientation_deg, gain_db=gain_db,
    )


def rectangular_array(
    rows, cols, spacing_x, spacing_y, *, origin=(0, 0), orientation_deg=0.0, gain_db=0.0,
):
    """Build a row-major rectangular grid translated to origin."""
    rows = integer_at_least("rows", rows, 1)
    cols = integer_at_least("cols", cols, 1)
    x, y = position_2d("origin", origin)
    grid = generate_grid(rows, cols, spacing_x, spacing_y)
    return recorders_from_coordinates(
        {recorder_id: (x + dx, y + dy) for recorder_id, (dx, dy) in grid.items()},
        orientation_deg=orientation_deg, gain_db=gain_db,
    )
