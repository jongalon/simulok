# Prepared call catalogs

A catalog holds ready-to-use emission signals and describes how they were prepared. Organize the source WAVs by species and individual, inspect the collection, and build one prepared catalog from the calls you select. See the [quickstart](QUICKSTART.md) and the [catalog notebook](../notebooks/collection_and_call_catalog.ipynb) for a complete example.

## Organize and inspect a collection

```text
bird_calls/
  Parus_major/
    PM01/
      a.wav
      a.Table.1.selections.txt
      b.wav
    unknown/
      c.wav
  Athene_noctua/
    PM01/
      d.wav
```

Simulok checks for WAV files directly inside the individual folders, two levels below the collection root. Discovery reads names and paths. It leaves audio and annotations to the preparation step.

Call IDs use `species~individual~NNN`. Numbering starts at 001 for each individual and follows the source WAV names. Discovery sorts names by their case-folded NFC Unicode form, with the original name as a tiebreaker. The ID percent-encodes characters such as spaces, percent signs, and tildes when needed. Species and individual folder names are preserved in the catalog. Path components must be portable, and sibling labels and WAV stems must be distinct after case folding and Unicode normalization.

The reserved `unknown` folder is recognized case-insensitively. Each WAV in it receives a provisional individual ID such as `unknown_001`, skipping names already used by provided individuals of that species. Each record identifies whether the individual ID was `provided` or `generated`. Call IDs are assigned during discovery and retained in a selection. Reorganizing the collection can change the IDs on the next inspection.

`list_individuals()` returns `(species, individual_id)` pairs. Use a pair when two species share the same local label. A species filter can disambiguate a local label. Multiple values in the same filter are alternatives. An eligible call must match each filter supplied. Unknown labels or IDs raise an error. Building requires at least one selected call.

## Pair each WAV with Raven

For `a.wav`, place a Raven tab-delimited file named `a.Table.<number>.selections.txt` in the same directory, using ASCII digits for the table number. Names match case-insensitively. Multiple matching files raise an error. A missing table triggers a warning and makes the full WAV active. An empty table or a table with no channel-1 selection raises an error.

A table needs `Selection`, `Channel`, `Begin Time (s)`, and `End Time (s)`. Selection and channel numbers are positive integers. Simulok uses exactly one distinct selection on channel 1 and reads the first audio channel. Duplicate views can describe the same selection ID and time bounds. Their optional frequency values can fill in missing bounds and must agree where they overlap. Distinct channel-1 selections require a corrected table with a single interval covering the full call, including any pauses.

Times must be finite, ordered, and within the WAV duration. They are relative to the paired WAV. The optional `Low Freq (Hz)` and `High Freq (Hz)` columns may be absent or blank. Provided values must be finite and between zero and the original Nyquist frequency, with the lower bound at or below the upper bound. These bounds are metadata. Preparation does not apply a bandpass filter from them.

## Prepare the selected calls

`build_call_catalog()` reads the first channel, extracts the active span with real background margins, optionally denoises it at the original rate, resamples it, trims the margins, and normalizes the retained signal. Defaults are 0.3 seconds per margin and a 192,000 Hz catalog rate. The output directory must be new and outside the input collection.

The requested interval endpoints and the available margin lengths are converted to the nearest native sample, with ties going to the even index. Intervals are half-open, so the stop sample is excluded. Crop bounds are then mapped from the native clip grid to the resampled clip grid using the same rounding rule. The stored duration is the actual number of retained samples divided by the catalog sample rate. Samples within the active interval, including pauses, are kept in order.

RMS is measured after resampling and margin removal. The `fixed` strategy uses `target_rms_dbfs` and defaults to −15 dBFS. Set `normalization_strategy` to `mean`, `median`, or `p95` to derive the target from the selected calls' **linear** RMS measurements. Group strategies stage each measured waveform on disk and reuse it for normalization. This keeps memory bounded and uses the same samples even if a source later changes during the build. A selection with no retained samples, zero energy, or an unrepresentable normalized signal stops construction with a call-specific error. FLOAT WAVs preserve peaks above the nominal ±1 range.

### Optional denoising

Set `denoising=None` to leave denoising disabled, or `denoising={}` to enable the defaults. The methods are `spectral_gating`, `wiener`, and `spectral_subtraction`. The settings use native-rate samples.

| Parameter | Default |
| --- | --- |
| `method` | `spectral_gating` |
| `max_attenuation_db` | 12 |
| `window` | `hann` |
| `nperseg`, `nfft`, `hop_length` | 1024, 1024, 256 |
| `guard_margin_s`, `min_noise_windows` | 0.01, 5 |
| `threshold_db`, `transition_db` for gating | 3, 2 |
| `subtraction_factor` for spectral subtraction | 1.0 |

Noise estimation uses windows wholly inside the available clip and outside the protected activity. A recognized omission, such as too little usable background, produces a warning and a reason in the call record. Preparation then continues with the original clip samples. Invalid settings and unexpected failures stop the build.

## Load and move a catalog

```text
prepared_catalog/
  catalog.json
  preparation.json
  calls.csv
  audio/
    Parus_major/
      PM01/
        Parus_major~PM01~001.wav
```

`catalog.json` records the ID, collection reference, UTC creation time, Simulok source version, and species, individual, and call counts. `preparation.json` records the requested margins, sample rate, effective denoising settings, normalization strategy, and effective RMS target. `calls.csv` records the identity, original interval and optional frequency bounds, actual margins and duration, denoising result, and levels. The post-normalization RMS and peak describe the float32 samples saved in the WAV.

`audio_path` is relative to the catalog root. `original_audio_path` is relative to the absolute source collection recorded as `collection_path`. Both original references are descriptive. Move the entire catalog directory together and reload it with `CallCatalog.load(path)`. Loading reads the metadata and validates the prepared WAV headers. A [call record](CALL.md) loads its samples on demand.

Simulok stages the prepared files before claiming the output directory and writes the catalog descriptor last. Ordinary publication failures are rolled back. Following an interrupted process, an incomplete output directory can be discarded and the build rerun. Existing destination directories are rejected.

The preparation API and saved schema are specific to 0.3.0. To open older catalogs, use their corresponding Simulok version.
