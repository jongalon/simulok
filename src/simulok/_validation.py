"""Input checks shared by acoustic session parameters."""

import math
from numbers import Integral, Real

from simulok.collection import _portable_component


def finite_real(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def positive_real(name, value):
    value = finite_real(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def integer_at_least(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


def position_2d(name, value):
    if not isinstance(value, (tuple, list)):
        raise TypeError(f"{name} must be a tuple or list of two coordinates")
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two coordinates")
    return (finite_real(f"{name}.x", value[0]), finite_real(f"{name}.y", value[1]))


def nonempty_label(name, value):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")
    return value


def portable_id(name, value):
    value = nonempty_label(name, value)
    try:
        # Recorder IDs become filename stems; use the same portable rule for sources.
        _portable_component(value)
        _portable_component(value + ".wav")
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error
    return value
