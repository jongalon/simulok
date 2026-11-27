# Call

A `Call` represents one selected vocalization in a WAV file. It can span several notes and include silence between them. Use the [catalog guide](CALL_CATALOG.md) for Raven extraction, audio preparation, and storage.

## Define a vocalization

```python
from simulok.call import Call

call = Call(
    call_id="call_001",
    audio_path="recordings/bird.wav",
    species="Parus major",
    individual_id="bird_01",
    source_recording_id="field_recording_07",
    active_intervals=[(0.2, 0.7), (0.5, 0.9)],
)

samples, sample_rate = call.load_audio()
```

- `call_id` is a nonempty string that must be unique within its catalog. The ID of a source recording can be stored separately as `source_recording_id`.
- `species` is required for a new `Call`. Supply an `individual_id` if you know the individual, and reuse it only for calls from that same individual. If it is omitted, the catalog can assign a provisional ID. A provisional ID records an unresolved identity.
- `active_intervals` is a list of `(start, end)` tuples in seconds relative to the start of this WAV. Each interval must be finite, nonnegative at the start, and have positive duration. Intervals may overlap or appear out of order. `None` means that intervals were unavailable, and `[]` records an explicitly empty list. The active RMS calculation uses their union.
- Put source references or extraction details in `provenance` and other call-specific information in `metadata`. Both dictionaries are deep-copied into the object. Use JSON-serializable values for catalog persistence.

## Read and validate audio

A relative `audio_path` is resolved from the working directory when accessed outside a catalog. `sample_rate` in Hz and `duration` in seconds read the WAV header. `load_audio()` reads all samples and returns a one-dimensional array for mono or a `(samples, channels)` array for multichannel input. It rejects empty or nonfinite audio and active intervals beyond the WAV duration.

`validate_audio()` performs the same read and validation and returns `None` on success. These methods load the whole signal into memory. Use `CallCatalog.validate()` for catalog-level checks, including stored checksums. Channel selection on catalog import and resampling or normalization are separate steps. [Catalog validation](CALL_CATALOG.md#8-validation)
