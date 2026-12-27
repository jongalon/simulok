# Configure and validate a session

A `Scenario` describes the physical and biological conditions of one session. A `SimulationConfig` specifies the recorded duration, sample rate, encoding, and execution seed. Validate both against a prepared catalog before generating a session. The [scenario notebook](../notebooks/scenario_and_simulation_config.ipynb) shows the workflow with two individuals.

## Recorders and arrays

A `Recorder` has a two-dimensional position in meters, an ID, an orientation, and a gain. Capture is idealized and omnidirectional. Orientation is descriptive, in degrees counterclockwise from the positive x axis. Gain defaults to 0 dB. It represents a multiplier of `10 ** (gain_db / 20)` on the captured signal and ambient background.

Use a list of individual recorders or an array helper.

| Helper | Layout |
| --- | --- |
| `recorders_from_coordinates(coordinates)` | A sequence of coordinate pairs or a mapping from explicit IDs to coordinates |
| `linear_array(count, spacing_m, origin=..., angle_deg=...)` | A line starting at the origin and extending at the given angle |
| `circular_array(count, radius_m, center=..., start_angle_deg=...)` | A circle with the first recorder at the start angle, ordered counterclockwise |
| `rectangular_array(rows, cols, spacing_x, spacing_y, origin=...)` | A rectangular grid in row-major order |

The helpers accept common `orientation_deg` and `gain_db` values. Set individual settings by constructing a `Recorder` or replacing one entry with `dataclasses.replace()`. A scenario assigns missing IDs in list order, skipping explicit IDs. The helpers return numbered lists. IDs must be portable as filenames and unique within their role after case folding and Unicode normalization. Multiple recorder channels can share a position. The scenario requires at least one recorder.

## Biological sources and events

Each `Source` represents one catalog identity, identified by `(species, individual_id)`. An `Event` references a prepared call, a fixed emission position, and a start time in seconds. Its duration comes from the catalog. A source orders a copy of its events by start time and numbers them `E001`, `E002`, and so on. Identify an event within the scenario by `(source_id, event_id)`.

A source can change position between emissions. Emissions from the same individual may touch at their boundaries. They may not overlap. Different individuals can emit at the same time. The same biological identity may occur in only one source. Empty source lists and empty schedules are valid. Build a new source or scenario when editing the lists so the IDs are assigned from the updated configuration.

## Environment and propagation

`Environment` describes white Gaussian ambient noise. It is enabled by default with a 30 dB reference SNR and a 0 dB standard deviation between recorders. The reference compares the ambient level with the catalog's RMS normalization target before propagation. The scenario seed will control variation in the assigned reference SNR. The execution seed will control the background waveforms.

`PropagationModel` describes free-field travel time and attenuation. The defaults are a sound speed of 343 m/s and a reference distance of 1 m. For distance `d`, travel time is `d / speed_of_sound_m_s` and amplitude gain is `reference_distance_m / max(d, reference_distance_m)`. The gain stays at unity inside the reference distance while the delay still uses the actual distance. A source position coinciding with a recorder is invalid.

## Output configuration and validation

```python
from simulok import (
    CallCatalog, Environment, Event, PropagationModel, Scenario, SimulationConfig,
    Source, rectangular_array, validate_simulation,
)

catalog = CallCatalog.load("prepared_catalog")
call = catalog.list_calls()[0]
recorders = rectangular_array(rows=2, cols=2, spacing_x=20, spacing_y=15)
source = Source(
    source_id="S01",
    species=call.species,
    individual_id=call.individual_id,
    event_schedule=[Event(call.call_id, position=(6, 5), start_time_s=1.0)],
)
scenario = Scenario(
    recorders=recorders,
    sources=[source],
    environment=Environment(reference_snr_db=30, reference_snr_std_db=2),
    propagation_model=PropagationModel(),
    seed=42,
)
config = SimulationConfig(duration_s=1 + call.duration_s + 0.25)
validate_simulation(scenario, catalog, config)
```

The default output is 60 s at 48 kHz as WAV PCM_16, with execution seed 42. The output rate must be at most the catalog rate. Supported combinations are WAV and AIFF with PCM_16, PCM_24, PCM_32, or FLOAT, and FLAC with PCM_16 or PCM_24. SoundFile must support the requested pair in the current environment.

The effective session duration is `round(duration_s * sample_rate) / sample_rate`, with ties rounded to the even integer. Configurations that round to zero samples are invalid. Every emission must start within the effective duration and finish at or before its end. Boundary comparisons allow one floating-point step for roundoff when times touch. The validator checks every event against the catalog, its biological identity, the session duration, and the recorder positions. It reopens the catalog to check the WAV headers and reads each referenced call once to check its samples. The catalog is required even in an empty session because it defines the internal rate and ambient reference level.

Validation produces no recordings or noise realizations. Output-directory checks and continuous signal generation belong to session rendering.

The 0.3.0 objects describe a continuous session. Event-by-event scenario files from earlier releases use their original version.
