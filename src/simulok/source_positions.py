"""Generation and validation of stationary two-dimensional source positions."""

import math
from numbers import Integral, Real

import numpy as np

from simulok.geometry import validate_geometry


def _positive_integer(name: str, value: object) -> int:
    """Validate a strictly positive integer, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _limits(name: str, value: tuple | list) -> tuple[float, float]:
    """Validate a finite, nondegenerate interval in meters."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError(f"{name} must contain exactly two bounds")
    for bound in value:
        if isinstance(bound, bool) or not isinstance(bound, Real):
            raise TypeError(f"{name} bounds must be real numbers")
        if not math.isfinite(bound):
            raise ValueError(f"{name} bounds must be finite")
    lower, upper = map(float, value)
    if lower >= upper or not math.isfinite(upper - lower):
        raise ValueError(f"{name} must have a finite, positive span")
    return lower, upper


def _min_distance(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("min_distance must be a real number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("min_distance must be finite and non-negative")
    return float(value)


def validate_source_positions(
    source_positions: dict[str, tuple[float, float]],
    min_distance: float = 0.0,
) -> None:
    """Validate unique 2D source positions and optional minimum separation.

    Coordinates are in meters and may be negative. Manual identifiers need not
    follow the generated P001 convention. The input dictionary is unchanged.
    """
    distance = _min_distance(min_distance)
    validate_geometry(source_positions)
    if distance == 0:
        return

    items = list(source_positions.items())
    for i, (first_id, first) in enumerate(items):
        for second_id, second in items[i + 1 :]:
            separation = math.hypot(first[0] - second[0], first[1] - second[1])
            if separation < distance:
                raise ValueError(
                    f"Source positions {first_id} and {second_id} are "
                    f"{separation:g} m apart; minimum is {distance:g} m"
                )


def generate_source_positions(
    method: str,
    recorder_geometry: dict[str, tuple[float, float]] | None = None,
    x_limits: tuple[float, float] | None = None,
    y_limits: tuple[float, float] | None = None,
    n_positions: int | None = None,
    rows: int | None = None,
    cols: int | None = None,
    min_distance: float = 0.0,
    seed: int | None = None,
    max_attempts: int = 1000,
) -> dict[str, tuple[float, float]]:
    """Sample stationary source positions in a rectangular domain.

    Uniform sampling draws ``n_positions`` independently per attempt.
    Stratified sampling divides the domain into ``rows * cols`` strata and
    selects ``n_positions`` distinct strata (all if omitted), drawing one
    point in each. Strata are visited in bottom-to-top, left-to-right order.
    The *entire* candidate configuration is rejected if any pair is too close.
    There is no guarantee of finding a feasible configuration.

    Generated IDs are P001, P002, ... in output order. Given the same seed,
    inputs, and NumPy random generator behavior, results are reproducible.
    Persist positions instead of resampling when a spatial design is frozen.
    """
    if method not in ("uniform", "stratified"):
        raise ValueError("method must be 'uniform' or 'stratified'")

    if recorder_geometry is not None:
        validate_geometry(recorder_geometry)

    if x_limits is None:
        if recorder_geometry is None:
            raise ValueError("x_limits or recorder_geometry is required")
        xs = [coords[0] for coords in recorder_geometry.values()]
        x_limits = (min(xs), max(xs))
    if y_limits is None:
        if recorder_geometry is None:
            raise ValueError("y_limits or recorder_geometry is required")
        ys = [coords[1] for coords in recorder_geometry.values()]
        y_limits = (min(ys), max(ys))

    x_min, x_max = _limits("x_limits", x_limits)
    y_min, y_max = _limits("y_limits", y_limits)
    distance = _min_distance(min_distance)
    attempts = _positive_integer("max_attempts", max_attempts)

    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError("seed must be a non-negative integer or None")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        seed = int(seed)

    total_strata = 0

    if method == "uniform":
        if rows is not None or cols is not None:
            raise ValueError("rows and cols are only allowed for stratified sampling")
        count = _positive_integer("n_positions", n_positions)
    elif method == "stratified":
        if rows is None or cols is None:
            raise ValueError("rows and cols are required for stratified sampling")
        rows = _positive_integer("rows", rows)
        cols = _positive_integer("cols", cols)
        total_strata = rows * cols
        count = total_strata if n_positions is None else _positive_integer(
            "n_positions", n_positions
        )
        if count > total_strata:
            raise ValueError("n_positions cannot exceed rows * cols")

    # A necessary (not sufficient) feasibility condition for two or more points.
    if count > 1 and distance > math.hypot(x_max - x_min, y_max - y_min):
        raise ValueError("min_distance exceeds the domain diagonal")

    rng = np.random.default_rng(seed)
    id_width = max(3, len(str(count)))

    for _ in range(attempts):
        if method == "uniform":
            sampled = [
                (float(rng.uniform(x_min, x_max)), float(rng.uniform(y_min, y_max)))
                for _ in range(count)
            ]
        else:
            assert rows is not None
            assert cols is not None
            chosen = sorted(
                int(index)
                for index in rng.choice(total_strata, size=count, replace=False)
            )
            dx = (x_max - x_min) / cols
            dy = (y_max - y_min) / rows
            sampled = []
            for index in chosen:
                row, col = divmod(index, cols)
                # Recompute from the domain bounds to avoid accumulated steps.
                x_left = x_min + col * dx
                x_right = x_max if col == cols - 1 else x_min + (col + 1) * dx
                y_low = y_min + row * dy
                y_high = y_max if row == rows - 1 else y_min + (row + 1) * dy
                sampled.append(
                    (float(rng.uniform(x_left, x_right)),
                     float(rng.uniform(y_low, y_high)))
                )

        result = {f"P{i:0{id_width}d}": point for i, point in enumerate(sampled, 1)}
        try:
            validate_source_positions(result, min_distance=distance)
        except ValueError:
            continue
        return result

    raise ValueError(
        f"Could not generate {count} positions with min_distance={distance:g} m "
        f"after {attempts} complete-configuration attempts"
    )
