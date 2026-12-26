# Prepare a call catalog

Start with a directory of WAV files arranged as `bird_calls/<species>/<individual>/<call>.wav`. Pair a WAV with a Raven selection table to mark the active span. If the table is absent, Simulok warns and uses the entire WAV.

## Inspect and select

```python
from simulok import CallCatalog, build_call_catalog, load_collection

collection = load_collection("bird_calls")
print(collection.list_species())
print(collection.list_individuals())

for call in collection.list_calls():
    print(call.call_id, call.audio_path.name)

selection = collection.select(
    species=["Parus_major"],
    individual_ids=["PM01"],
)
```

Adjust the filters to match your collection. Omit them to use the full collection or pass `call_ids` to choose specific WAVs. Use `(species, individual_id)` pairs to distinguish local labels shared across species.

## Prepare and reopen

```python
build_call_catalog(selection, "prepared_catalog")

catalog = CallCatalog.load("prepared_catalog")
call = catalog.list_calls()[0]
samples, sample_rate = call.load_audio()
print(f"{call.call_id}: {call.duration_s:.3f} s at {sample_rate:,} Hz")
```

The prepared directory contains mono float32 WAVs and metadata. You can move it as a unit and open it independently of the collection. See the [catalog guide](CALL_CATALOG.md) for Raven naming, level strategies, and denoising. The [notebook](../notebooks/collection_and_call_catalog.ipynb) generates its own small test inputs.

For the published event-based workflow, use the [Simulok 0.2.0 quickstart](https://github.com/jongalon/simulok/blob/v0.2.0/docs/QUICKSTART.md).
