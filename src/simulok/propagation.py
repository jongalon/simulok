"""Free-field acoustic propagation utilities."""

import math
from numbers import Real

from simulok.geometry import validate_geometry


def calculate_free_field(
    source_position: tuple[float, float],
    recorder_geometry: dict[str, tuple[float, float]],
    sound_speed_m_s: float,
    reference_distance_m: float = 1.0,
) -> dict:
    """Calculate free-field distances, absolute delays, and relative gains.

    Source and recorders are stationary and assumed to have equal heights.
    Coordinates and reference distance are expressed in meters. Acoustic
    propagation is spherical in three dimensions despite 2D input geometry.
    Digital amplitudes are relative, not calibrated sound pressures.

    The original recorder order is preserved. No audio is processed.
    """
    validate_geometry(recorder_geometry)

    if not isinstance(source_position, (tuple, list)) or len(source_position) != 2:
        raise TypeError("source_position must contain exactly two coordinates")
    for coordinate in source_position:
        if isinstance(coordinate, bool) or not isinstance(coordinate, Real):
            raise TypeError("source coordinates must be real numbers")
        if not math.isfinite(coordinate):
            raise ValueError("source coordinates must be finite")

    for name, value in (
        ("sound_speed_m_s", sound_speed_m_s),
        ("reference_distance_m", reference_distance_m),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    sx, sy = map(float, source_position)
    speed = float(sound_speed_m_s)
    reference = float(reference_distance_m)
    receivers = {}

    for recorder_id, (rx, ry) in recorder_geometry.items():
        distance = math.hypot(float(rx) - sx, float(ry) - sy)
        if distance == 0.0:
            raise ValueError(f"Source and recorder {recorder_id} coincide")

        delay = distance / speed
        gain = reference / distance
        if not all(math.isfinite(v) for v in (distance, delay, gain)):
            raise ValueError(f"Non-finite propagation result for {recorder_id}")
        receivers[recorder_id] = {
            "distance_m": distance,
            "delay_s": delay,
            "gain": gain,
        }

    return {
        "model": "free_field",
        "sound_speed_m_s": speed,
        "reference_distance_m": reference,
        "receivers": receivers,
    }


def apply_propagation(audio, sample_rate: int, propagation: dict) -> dict:
    """Apply integer-sample delays and relative gains to a mono source signal.

    Every receiver shares sample zero as its time origin. Delays are rounded
    to the nearest sample (ties to even), without fractional interpolation.
    The output includes zero padding for the largest receiver delay and never
    clips or normalizes amplitudes. No noise is added.

    Parameters
    ----------
    audio : array_like
        Nonempty mono source samples.
    sample_rate : int
        Output sampling frequency in samples per second.
    propagation : dict
        Model result containing ``receivers`` in recorder order. Each receiver
        requires ``delay_s`` (nonnegative) and ``gain`` (finite, positive).

    Returns
    -------
    dict
        ``audio`` is a float64 array shaped (samples, recorders), accompanied
        by ``sample_rate``, ``recorder_ids``, and per-recorder ``timing``.
        ``timing`` preserves analytic, integer-sample applied, and error delays.
    """
    from numbers import Integral

    import numpy as np

    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(
        sample_rate, Integral
    ) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")

    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("audio must be a nonempty mono signal")
    if not np.isfinite(samples).all():
        raise ValueError("audio must contain only finite samples")

    if not isinstance(propagation, dict):
        raise TypeError("propagation must be a dictionary")
    receivers = propagation.get("receivers")
    if not isinstance(receivers, dict) or not receivers:
        raise ValueError("propagation must contain nonempty receivers")

    delays = []
    gains = []
    timing = {}
    for recorder_id, values in receivers.items():
        if not isinstance(recorder_id, str) or not recorder_id.strip():
            raise ValueError("recorder IDs must be nonempty strings")
        if not isinstance(values, dict):
            raise TypeError(f"receiver {recorder_id} must be a dictionary")
        for field in ("delay_s", "gain"):
            value = values.get(field)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"receiver {recorder_id}: {field} must be real")
            if not math.isfinite(value):
                raise ValueError(f"receiver {recorder_id}: {field} must be finite")
        delay_s = float(values["delay_s"])
        gain = float(values["gain"])
        if delay_s < 0 or gain <= 0:
            raise ValueError(f"receiver {recorder_id}: invalid delay or gain")
        delay_samples_exact = delay_s * int(sample_rate)
        # Reject integer conversion of enormous or non-finite sample counts.
        if not math.isfinite(delay_samples_exact) or delay_samples_exact > 2**53:
            raise ValueError(f"receiver {recorder_id}: delay is too large")
        delay_samples = int(round(delay_samples_exact))
        delays.append(delay_samples)
        gains.append(gain)
        applied_s = delay_samples / int(sample_rate)
        timing[recorder_id] = {
            "analytic_delay_s": delay_s,
            "applied_delay_samples": delay_samples,
            "applied_delay_s": applied_s,
            "delay_error_s": applied_s - delay_s,
        }

    n_samples = len(samples) + max(delays)
    result = np.zeros((n_samples, len(receivers)), dtype=np.float64)
    for column, (delay, gain) in enumerate(zip(delays, gains)):
        result[delay : delay + len(samples), column] = samples * gain

    if not np.isfinite(result).all():
        raise ValueError("propagation produced non-finite audio")

    return {
        "audio": result,
        "sample_rate": int(sample_rate),
        "recorder_ids": list(receivers),
        "timing": timing,
    }
