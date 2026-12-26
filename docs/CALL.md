# Prepared call records

Use the catalog to access a prepared vocalization. The record carries its identity, waveform path, native and prepared sample rates, duration, and the preparation metadata recorded in `calls.csv`.

```python
from simulok import CallCatalog

catalog = CallCatalog.load("prepared_catalog")
call = catalog.list_calls()[0]
samples, sample_rate = call.load_audio()
```

Use `catalog.get_call(call_id)` when you have a call ID. `call.audio_path` points to the stored mono FLOAT WAV. `load_audio()` returns a one-dimensional NumPy float32 array and its rate in hertz. The sample count and sample rate determine `call.duration_s`.

`original_start_s` and `original_end_s` describe the interval on the original WAV timeline. The prepared waveform begins at the resampled active span and includes any pauses within it. `rms_after_normalization_dbfs` and `peak_dbfs` describe the stored samples. See the [catalog guide](CALL_CATALOG.md) for discovery, preparation, and portability.
