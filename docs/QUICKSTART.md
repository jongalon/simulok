# Quickstart

Run a complete simulation with a synthetic tone and two recorders. The example creates its inputs locally. Install Simulok from PyPI by following the [installation instructions](../README.md#installation).

In a working directory where `simulok-quickstart/` is available as a new directory, save the block below as `quickstart.py` and run `python quickstart.py`. For another run, choose a new value for `run`.

```python
from pathlib import Path

import numpy as np
import soundfile as sf

from simulok.audio_preparation import prepare_catalog
from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.events import generate_events
from simulok.geometry import build_recorder_config
from simulok.scenario import build_scenario, load_scenario, save_scenario
from simulok.simulation import simulate_scenario
from simulok.sources import build_sources

run = Path("simulok-quickstart")
run.mkdir()

# Generate a 1 kHz tone with a smooth envelope and add silence on both sides.
source_rate = 24000
time = np.arange(source_rate // 2) / source_rate
tone = 0.4 * np.sin(2 * np.pi * 1000 * time) * np.hanning(time.size)
source_wav = run / "tone.wav"
sf.write(source_wav, np.pad(tone, source_rate // 10), source_rate, subtype="FLOAT")

# Define the active interval in seconds from the start of the source WAV.
original = CallCatalog("original", run / "original")
original.add_call(
    Call(
        "tone_001",
        source_wav,
        species="Synthetic tone",
        individual_id="source_01",
        source_recording_id="generated_tone",
        active_intervals=[(0.1, 0.6)],
    )
)
original.finalize()

# Resample to the simulation rate and scale the active RMS to 0.1.
sample_rate = 48000
prepared = prepare_catalog(
    original,
    output_dir=run / "prepared",
    catalog_id="prepared",
    sample_rate=sample_rate,
    normalization="active_rms",
    target_strategy="fixed",
    target_level=0.1,
)
prepared.validate()

# Geometry uses (x, y) coordinates in meters.
recorders = build_recorder_config({"R01": (0, 0), "R02": (0, 4)}, sample_rate)
sources = build_sources(prepared)
positions = {"P001": (3, 0)}
events = generate_events(prepared, sources, positions)
scenario = build_scenario(
    scenario_id="tone_demo",
    catalog=prepared,
    sources=sources,
    positions=positions,
    events=events,
    recorders=recorders,
    propagation={
        "model": "free_field",
        "sound_speed_m_s": 343.0,
        "reference_distance_m": 1.0,
    },
    noise={"model": "white_gaussian", "snr_ref_db": 30.0, "seed": 42},
    recording={"pre_roll_s": 0.1, "post_roll_s": 0.2},
)

# Reload the saved scenario to check its reference to the prepared catalog.
scenario_file = save_scenario(scenario, run / "scenario")
scenario = load_scenario(scenario_file)

# Consume the iterator to finish writing every event and the CSV index.
for result in simulate_scenario(scenario, output_dir=run / "outputs"):
    print(f"{result['event_id']}: {result['sample_rate']} Hz")
    for recorder_id, info in result["metadata"]["recorders"].items():
        print(
            f"{recorder_id}: {info['distance_m']:.1f} m, "
            f"arrival {info['arrival_start_s']:.6f} s, "
            f"relative gain {info['gain']:.3f}"
        )
```

## Read the results

Open `simulok-quickstart/outputs/scenario_tone_demo/recordings.csv`. It has one row per event and recorder. Resolve `wav_path` relative to the scenario's export directory. In `event_E001/`, the two mono floating-point WAVs share a sample rate, length, and time origin. The same directory holds `metadata.json`.

| JSON fields | Use |
| --- | --- |
| `identity`, `recorders` | Relate each WAV to its recorder and to the scenario, event, source, and call IDs. Recorder entries include distance in meters, linear gain, analytic and applied delays, and arrival times. |
| `recording` | Read the sample rate in Hz, sample count, duration, and emission start. Emission and arrival timestamps are in seconds from the first sample of the event recording. |
| `acoustics`, `recorders` | Read effective models and per-event settings, reference signal power, expected noise power, the base noise seed, and the derived recorder seeds. Powers are in squared digital amplitude units. |
| `simulok_version`, `result_schema_version` | Identify the installed package version and result format. Catalogs and scenarios record separate schema versions in their saved JSON. |

In this run, R01 is 3 m from the source, with gain 1/3. R02 is 5 m away, with gain 1/5, and receives a weaker and later copy of the tone. Use `arrival_start_s` for the arrival applied on the sample grid.

## Adapt the example

Keep recorder and source positions in meters and event timing and recording padding in seconds. Use `generate_grid(rows, cols, spacing_x, spacing_y)` for regular recorder geometry or `generate_source_positions()` for generated source positions. Use `noise={"model": "none"}` for a clean recording. With the white Gaussian model in the example, pass `event_overrides={"E001": {"noise": {"snr_ref_db": 20.0}}}` to `build_scenario()` to change the reference SNR for that event.

Use the [catalog guide](CALL_CATALOG.md) to prepare your own audio. Keep the saved scenario and its prepared catalog in the same relative layout when moving them. On reload, a scenario saved with a catalog fingerprint checks the catalog content it references. See [catalog and scenario integrity](CALL_CATALOG.md#9-catalog-and-scenario-integrity) for verification and legacy formats.

Consume the simulation iterator to completion so the full export and its CSV are written. Use a new output directory for each run. `overwrite=True` replaces matching event directories and rewrites the CSV for a full export. Older directories for events outside that run can remain. An interrupted run can leave partial output. Simulok provides no built-in checksum verification for exported results.

## Model assumptions and reproducibility

The two-dimensional geometry assumes stationary sources and recorders at equal heights. At distance $d>0$, free-field spherical spreading applies linear gain $g=d_\mathrm{ref}/d$. The analytic delay is $d/c$ seconds, with sound speed $c$ in m/s. At sample rate $f_s$, the applied delay is $\mathrm{round}(f_s d/c)$ samples. The model omits reverberation and fractional-sample delays.

White Gaussian noise uses independent pseudorandom draws by recorder. For prepared-signal mean-square reference power $P_\mathrm{ref}$ and reference SNR $S_\mathrm{ref}$ in dB, expected noise power is $P_\mathrm{ref}10^{-S_\mathrm{ref}/10}$. The corresponding predicted received SNR over the same signal window is $S_\mathrm{ref}+20\log_{10}(g)$ dB. Finite noise realizations can differ from that prediction. [Normalization](CALL_CATALOG.md#prepare-a-catalog) sets digital levels. Expressing them as sound pressure levels requires external calibration.

Run [E01](../notebooks/E01_free_field_compact.ipynb) before [E02](../notebooks/E02_ambient_noise_validation.ipynb), which uses its outputs. Both use synthetic audio and check the implementation under controlled conditions. Keep the catalog, scenario, and seeds for reruns. Record the package artifact or development commit and computational environment externally, since environment changes can affect numerical results.
