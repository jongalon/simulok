# Quickstart

This example creates a synthetic vocalization and renders two synchronized mono recordings. It requires an installed Simulok 0.3.0 and writes only to a temporary directory.

## Prepare a CallCatalog

The source WAV is stored under species and individual directories. Its paired Raven table describes one active interval on the first channel.

```python
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from simulok import (
    CallCatalog, Environment, Event, Scenario, SimulationConfig, SimulationEngine,
    Source, build_call_catalog, load_collection, recorders_from_coordinates,
)

demo = TemporaryDirectory(prefix="simulok-quickstart-")
root = Path(demo.name)
collection_path = root / "calls"
folder = collection_path / "Example_species" / "I01"
folder.mkdir(parents=True)

input_rate = 48_000
duration_s = 0.2
time = np.arange(round(duration_s * input_rate)) / input_rate
test_call = 0.25 * np.sin(2 * np.pi * 2000 * time) * np.hanning(time.size)
sf.write(folder / "call.wav", test_call, input_rate, subtype="FLOAT")
(folder / "call.Table.1.selections.txt").write_text(
    "Selection\tChannel\tBegin Time (s)\tEnd Time (s)\n"
    f"1\t1\t0\t{duration_s}\n",
    encoding="utf-8",
)

collection = load_collection(collection_path)
selection = collection.select(species=["Example_species"], individual_ids=["I01"])
build_call_catalog(selection, root / "catalog")
catalog = CallCatalog.load(root / "catalog")
call = catalog.list_calls()[0]
```

The catalog defaults to mono FLOAT WAV at 192 kHz and an RMS target of −15 dBFS. See the [catalog guide](CALL_CATALOG.md) for selection, margin handling, and denoising.

## Specify and render a session

A `Scenario` defines physical conditions and emission schedules. A `SimulationConfig` sets the duration, sample rate, and encoding of the recordings. The engine validates both against the prepared catalog before rendering. The two emissions below represent the same animal calling from different positions.

```python
recorders = recorders_from_coordinates({"R01": (0, 0), "R02": (20, 0)})
source = Source(
    source_id="S01",
    species=call.species,
    individual_id=call.individual_id,
    event_schedule=[
        Event(call.call_id, position=(6, 4), start_time_s=0.25),
        Event(call.call_id, position=(12, 5), start_time_s=1.0),
    ],
)
scenario = Scenario(
    recorders=recorders,
    sources=[source],
    environment=Environment(enabled=True, reference_snr_db=35),
)
config = SimulationConfig(duration_s=2.0, sample_rate=48_000, seed=42)
session = SimulationEngine().run(scenario, catalog, config, root / "session")
```

## Read the recordings and arrival times

```python
with (session / "recordings.csv").open(encoding="utf-8", newline="") as file:
    for row in csv.DictReader(file):
        samples, rate = sf.read(session / row["audio_path"])
        print(f"{row['recorder_id']}: {len(samples):,} mono samples at {rate:,} Hz")

with (session / "arrivals.csv").open(encoding="utf-8", newline="") as file:
    for row in csv.DictReader(file):
        arrival = float(row["arrival_time_effective_s"])
        print(f"{row['source_id']}/{row['event_id']} at {row['recorder_id']}: {arrival:.6f} s")
```

Expect two PCM_16 WAVs of 96,000 samples each, two emission rows, and four arrival rows. The WAVs share a time origin. An effective arrival is measured on the internal catalog grid. The WAV samples are on the output grid.

To keep a session, choose a fresh persistent output directory and keep the prepared catalog at a stable location relative to it. See the [scenario guide](SCENARIO.md), [simulation guide](SIMULATION.md), and [continuous session notebook](../notebooks/continuous_session.ipynb) for the remaining settings and metadata.
