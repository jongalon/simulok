# Changelog

This file records notable changes to Simulok. Its format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the [Simulok versioning policy](VERSIONING.md).

## Unreleased

## [0.3.0] - 2026-12-28

### Added

- Add a collection-to-session workflow covering directory-based WAV and Raven selection, prepared call catalogs, physical scenarios, output settings, and continuous simulation.
- Export synchronized mono recordings with session settings, emission timings, receiver arrival indices, and encoding diagnostics. Support WAV, AIFF, and FLAC lossless encodings.
- Add a [synthetic end-to-end validation](notebooks/scientific_validation.ipynb) covering preparation, timing, attenuation, overlap, ambient noise, and encoding.

### Changed

- Replace the original/prepared catalog pipeline and event-by-event export with one prepared catalog and a continuous session. Catalogs, scenarios, and recording indexes from 0.2.0 retain their original format and use the 0.2.0 workflow.
- Separate physical scenario settings from rendering settings. The nominal ambient SNR now references the prepared catalog's RMS target, and ambient noise continues across the whole session.
- Archive the [0.2.0 notebooks](notebooks/archive/README.md) with their scientific results and attribution.

### Scientific impact

- Propagation uses capped free-field gain and rounds combined emission and travel time on the catalog grid. The recording grid may use a lower rate. The exported applied arrival index is on the catalog grid.
- The model represents fixed microphones and stationary emissions in 2D, with ideal synchronization and independent white Gaussian ambient noise. Echoes, directionality, movement during an emission, and real-world localization performance are outside this validation.

## [0.2.0] - 2026-12-08

### Added

- BL-009: Add opt-in stationary spectral denoising to catalog preparation, with soft spectral gating, Wiener filtering, and power spectral subtraction. Record each call's effective configuration and processing outcome in the existing catalog schema. See the [catalog preparation guide](docs/CALL_CATALOG.md#optional-denoising).
- BL-024: Include the project README as the Markdown description on PyPI. Documentation links in that description resolve to GitHub.

### Scientific impact

- Catalog preparation applies denoising at the original sample rate before resampling and normalization. Denoising is disabled by default. When enabled with default settings, soft spectral gating limits per-bin attenuation to 12 dB, a compromise established on synthetic signals.
- Results depend on how well the noise profile represents the background. Denoising can attenuate weak harmonics and introduce artifacts such as musical noise. Performance on real vocalizations and effects on acoustic localization and individual identification remain unvalidated.

## [0.1.0] - 2026-12-05

### Added

- Extract annotated audio excerpts from Raven selection tables and assemble them into portable call catalogs with call identities and provenance.
- Prepare reusable catalogs with resampled mono audio, configurable level normalization, and preparation metadata.
- Define and visualize 2D recorder geometry, individual sources, source positions, and stationary acoustic events.
- Save and load scenario configurations with recorder settings and per-event propagation and noise overrides.
- Simulate individual events or complete scenarios and export one floating-point WAV per recorder, JSON event metadata, and a CSV index for exported scenarios.
- Add worked examples for free-field propagation and ambient noise in the [E01](notebooks/archive/E01_free_field_compact.ipynb) and [E02](notebooks/archive/E02_ambient_noise_validation.ipynb) notebooks.

- Record SHA-256 checksums for stored WAV and annotation files in finalized catalog schema `2`. Scenario schema `3` binds the scenario to the prepared catalog metadata and checksums.

- Add a runnable synthetic quickstart and update the call and catalog guides.

### Changed

- Continue reading catalog schemas `0` and `1` and scenario schema `2`. These formats retain their original scope of verification. Scenarios built against prepared catalogs without checksums are saved as schema `2`.

### Fixed

- Reject equivalent recorder, event, and scenario export names before writing, including case-only collisions on Windows.

### Scientific impact

- Audio preparation defaults to 192 kHz and an active RMS target of 0.1. Active RMS measures the union of annotated intervals. When active intervals are unavailable, preparation falls back to global RMS. Prepared catalogs store mono 32-bit floating-point WAV files.
- The free-field model assumes stationary sources and recorders at equal heights. It applies spherical spreading with amplitude gain inversely proportional to distance. Propagation delays are rounded to the nearest sample, and result metadata records both analytic and applied delays.
- Optional white Gaussian noise uses the prepared call's power before propagation to calculate the expected noise power. The SNR measured at each recorder can differ from the configured reference SNR because it depends on propagation and the finite noise realization. Noise seeds are derived from the base seed and scenario, event, and recorder identifiers.
