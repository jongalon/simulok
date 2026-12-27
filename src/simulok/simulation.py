"""Execution settings and preflight validation for an acoustic session."""

from dataclasses import dataclass
import math

import soundfile as sf

from simulok._validation import integer_at_least, nonempty_label, positive_real
from simulok.call_catalog import CallCatalog
from simulok.events import Event
from simulok.recorder import _recorder_keys
from simulok.scenario import Scenario, _check_sources
from simulok.sources import _event_id


_OUTPUT_SUBTYPES = {
    "WAV": {"PCM_16", "PCM_24", "PCM_32", "FLOAT"},
    "FLAC": {"PCM_16", "PCM_24"},
    "AIFF": {"PCM_16", "PCM_24", "PCM_32", "FLOAT"},
}


@dataclass(frozen=True)
class SimulationConfig:
    """Output duration, encoding, and random seed for one execution."""

    duration_s: float = 60.0
    sample_rate: int = 48_000
    output_format: str = "WAV"
    output_subtype: str = "PCM_16"
    seed: int = 42

    def __post_init__(self):
        duration = positive_real("duration_s", self.duration_s)
        rate = integer_at_least("sample_rate", self.sample_rate, 1)
        seed = integer_at_least("simulation seed", self.seed, 0)
        file_format = nonempty_label("output_format", self.output_format).upper()
        subtype = nonempty_label("output_subtype", self.output_subtype).upper()
        if subtype not in _OUTPUT_SUBTYPES.get(file_format, ()):
            raise ValueError(f"Unsupported output format/subtype: {file_format}/{subtype}")
        if not sf.check_format(file_format, subtype):
            raise ValueError(f"SoundFile does not support {file_format}/{subtype} in this environment")

        object.__setattr__(self, "duration_s", duration)
        object.__setattr__(self, "sample_rate", rate)
        object.__setattr__(self, "output_format", file_format)
        object.__setattr__(self, "output_subtype", subtype)
        object.__setattr__(self, "seed", seed)
        if self.n_output_samples == 0:
            raise ValueError("duration_s rounds to zero output samples")

    @property
    def n_output_samples(self):
        """Number of samples per recording, rounded to nearest with ties to even."""
        try:
            samples = self.duration_s * self.sample_rate
        except OverflowError as error:
            raise ValueError("duration_s and sample_rate must give a finite sample count") from error
        if not math.isfinite(samples):
            raise ValueError("duration_s and sample_rate must give a finite sample count")
        return round(samples)

    @property
    def duration_actual_s(self):
        """Session boundary in seconds on the output grid."""
        return self.n_output_samples / self.sample_rate


def validate_simulation(scenario, catalog, config):
    """Validate session inputs and read each scheduled waveform once."""
    schedule = _validate_inputs(scenario, catalog, config)
    for call in {call.call_id: call for _, _, call in schedule}.values():
        _load_prepared_samples(call)


def _validate_inputs(scenario, catalog, config):
    """Validate metadata and geometry and resolve events to prepared calls."""
    if not isinstance(scenario, Scenario):
        raise TypeError("scenario must be a Scenario")
    if not isinstance(catalog, CallCatalog):
        raise TypeError("catalog must be a prepared CallCatalog")
    if not isinstance(config, SimulationConfig):
        raise TypeError("config must be a SimulationConfig")

    _recorder_keys(scenario.recorders)
    if any(recorder.recorder_id is None for recorder in scenario.recorders):
        raise ValueError("Reconstruct Scenario to assign IDs after editing its recorder list")
    _check_sources(scenario.sources)

    try:
        stored = CallCatalog.load(catalog.path)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot validate prepared catalog {catalog.path}: {error}") from error
    if (
        stored.sample_rate != catalog.sample_rate
        or stored.target_rms_dbfs != catalog.target_rms_dbfs
        or stored.list_calls() != catalog.list_calls()
    ):
        raise ValueError("The prepared catalog has changed; reload it before validating")
    if config.sample_rate > stored.sample_rate:
        raise ValueError("Output sample_rate must not exceed the catalog sample rate")

    known_identities = set(stored.list_individuals())
    # Allow one floating-point step for arithmetic at touching boundaries.
    duration = config.duration_actual_s
    boundary = math.nextafter(duration, math.inf)
    schedule = []
    for source in scenario.sources:
        identity = (source.species, source.individual_id)
        if identity not in known_identities:
            raise ValueError(f"{source.source_id}: biological identity {identity!r} is not in the catalog")
        previous_start = -math.inf
        previous_end = 0.0
        for index, event in enumerate(source.event_schedule, 1):
            if not isinstance(event, Event):
                raise TypeError(f"{source.source_id}: event_schedule must contain Event objects")
            start = event.start_time_s
            if event.event_id != _event_id(index) or start < previous_start:
                raise ValueError(f"{source.source_id}: rebuild Source after editing its schedule")

            label = f"{source.source_id}/{event.event_id}"
            try:
                call = stored.get_call(event.call_id)
            except KeyError as error:
                raise ValueError(f"{label}: call {event.call_id!r} is not in the catalog") from error
            if (call.species, call.individual_id) != identity:
                raise ValueError(f"{label}: call {event.call_id!r} belongs to a different biological identity")

            end = start + call.duration_s
            if start >= duration or not math.isfinite(end) or not start < end <= boundary:
                raise ValueError(f"{label}: emission is outside the effective session duration")
            if previous_end > math.nextafter(start, math.inf):
                raise ValueError(f"{label}: emission overlaps the previous emission")
            previous_start, previous_end = start, end

            for recorder in scenario.recorders:
                try:
                    scenario.propagation_model.calculate(event.position, recorder.position)
                except ValueError as error:
                    raise ValueError(f"{label} at recorder {recorder.recorder_id}: {error}") from error
            schedule.append((source, event, call))
    return schedule


def _load_prepared_samples(call):
    samples, _ = call.load_audio()
    if not samples.any():
        raise ValueError(f"{call.call_id}: prepared waveform has zero energy")
    return samples
