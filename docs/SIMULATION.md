# Render a synchronized session

Use a prepared `CallCatalog`, a physical `Scenario`, and a `SimulationConfig` to render one session. See the [scenario guide](SCENARIO.md) for constructing the inputs and the [session notebook](../notebooks/continuous_session.ipynb) for an end-to-end example.

```python
from simulok import SimulationEngine

session_path = SimulationEngine().run(scenario, catalog, config, "session_01")
```

The engine runs the scenario preflight, then renders one recorder at a time. It reuses recent waveforms in a bounded cache and checks samples when first loaded. The session window has exactly the configured number of output samples. The internal buffer length is the integer ceiling of `n_output_samples * catalog_rate / output_rate`. Arrival indices start at zero and use the sum of emission time and travel time, rounded to the nearest catalog sample with ties to even. Emissions add where their received waveforms overlap. Arrivals at or beyond the buffer end retain a metadata row.

The engine applies the existing polyphase antialiasing filter to the whole recorder mix when the rates differ. The filter uses its default zero extension at the ends. The result is trimmed at the right to the required length. This preserves the session's shared time origin.

## Ambient noise and encoding

Ambient white Gaussian noise is generated over the whole output grid. Its pre-gain RMS is set by the catalog target minus the assigned reference SNR, in dB. The scenario seed controls SNR variation. The execution seed controls the draws. Each process uses a local NumPy generator with a separate process code and the UTF-8 bytes of the recorder ID in the SeedSequence spawn key. Reordering recorders and changing the emission schedule preserve the corresponding noise streams.

Recorder gain multiplies the sum of the signal and ambient noise. FLOAT stores amplitudes beyond ±1 within the float32 representation. PCM uses a scale of `2 ** (bits - 1)`, rounds to the nearest integer with ties to even, and limits to the integer endpoints. `overrange_samples` counts inputs with magnitude above 1. `clipped_samples` counts rounded codes changed by limiting. For example, +1 saturates in PCM because the positive endpoint is one code below unity. A value just below −1 can already round to the negative endpoint without saturation. The engine warns about either condition, measures the final RMS and peak from decoded samples, and applies no dither or output normalization.

## Read the output

| File | Contents |
| --- | --- |
| `recordings/` | One synchronized mono audio file per recorder |
| `scenario.json` and `simulation_config.json` | Physical inputs and output settings |
| `session.json` | Version, catalog reference, sample count, actual duration, and summary counts |
| `recordings.csv` | Relative audio paths, recorder settings, ambient levels, and encoding diagnostics |
| `events.csv` | Theoretical emission coordinates and times |
| `arrivals.csv` | Propagation, applied indices, effective arrival times, and received fractions |

Join emission rows by `(source_id, event_id)` and arrival rows by `(source_id, event_id, recorder_id)`. A received fraction is the part of the prepared signal inside the internal window before resampling. Zero means no samples were placed. To get the applied TDOA for two receivers, subtract their effective arrival times in the same order as the receiver pair. When no emissions are scheduled, both CSVs keep their headers. Empty ambient fields indicate disabled noise. Silent level fields are written as `-inf`.

The destination must be new. Internal audio paths are relative to the session root. Resolve `call_catalog_path` relative to the directory containing `session.json`. This keeps the reference valid when you move the catalog and session together and preserve their relative layout. The field uses forward slashes. It contains an absolute path when a relative path is unavailable, such as between different Windows drives. In that case, the catalog must remain at the recorded absolute location. The engine stores a reference to the input catalog. On an ordinary error the engine removes the directory it created. A process interruption can leave a directory without `session.json`. Treat it as incomplete and choose a fresh output directory. The engine publishes `session.json` last.

The [Quickstart](QUICKSTART.md) shows how to produce and inspect a complete synthetic session.
