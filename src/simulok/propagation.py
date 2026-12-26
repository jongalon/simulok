"""Free-field acoustic propagation utilities."""

from dataclasses import dataclass, field
import math
from numbers import Real

from simulok._validation import position_2d, positive_real
from simulok.geometry import validate_geometry


@dataclass(frozen=True)
class PropagationModel:
    """Free-field travel time and capped spherical-spreading attenuation."""

    speed_of_sound_m_s: float = 343.0
    reference_distance_m: float = 1.0
    model: str = field(default="free_field", init=False)

    def __post_init__(self):
        speed = positive_real("speed_of_sound_m_s", self.speed_of_sound_m_s)
        reference = positive_real("reference_distance_m", self.reference_distance_m)
        object.__setattr__(self, "speed_of_sound_m_s", speed)
        object.__setattr__(self, "reference_distance_m", reference)

    def calculate(self, source_position, recorder_position):
        """Return distance in meters, travel time in seconds, and amplitude gain."""
        sx, sy = position_2d("source position", source_position)
        rx, ry = position_2d("recorder position", recorder_position)
        distance = math.hypot(rx - sx, ry - sy)
        if distance == 0.0:
            raise ValueError("Source and recorder positions coincide")
        delay = distance / self.speed_of_sound_m_s
        reference = self.reference_distance_m
        gain = reference / max(distance, reference)
        if not math.isfinite(distance) or not math.isfinite(delay) or not 0 < gain <= 1:
            raise ValueError("Free-field distance, delay, and gain must be representable")
        return {"distance_m": distance, "delay_s": delay, "gain": gain}


def calculate_free_field(
    source_position: tuple[float, float],
    recorder_geometry: dict[str, tuple[float, float]],
    sound_speed_m_s: float,
    reference_distance_m: float = 1.0,
) -> dict:
    """Calculate distances, delays, and capped gains for a recorder geometry.

    Source and recorders are stationary and assumed to have equal heights.
    Propagation is spherical in three dimensions despite the 2D coordinates.
    The recorder order is preserved.
    """
    validate_geometry(recorder_geometry)
    model = PropagationModel(sound_speed_m_s, reference_distance_m)
    receivers = {
        recorder_id: model.calculate(source_position, position)
        for recorder_id, position in recorder_geometry.items()
    }
    return {
        "model": model.model,
        "sound_speed_m_s": model.speed_of_sound_m_s,
        "reference_distance_m": model.reference_distance_m,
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
