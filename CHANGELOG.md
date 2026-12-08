# Changelog

This file records notable changes to Simulok. Its format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the [Simulok versioning policy](VERSIONING.md).

## Unreleased

### Added

- Add opt-in stationary spectral denoising to catalog preparation, with spectral gating, Wiener filtering, and power spectral subtraction. Record the effective settings and outcome for each call. See the [catalog preparation guide](docs/CALL_CATALOG.md#optional-denoising).

## [0.1.0] - 2026-12-05

### Added

- Extract annotated audio excerpts from Raven selection tables and assemble them into portable call catalogs with call identities and provenance.
- Prepare reusable catalogs with resampled mono audio, configurable level normalization, and preparation metadata.
- Define and visualize 2D recorder geometry, individual sources, source positions, and stationary acoustic events.
- Save and load scenario configurations with recorder settings and per-event propagation and noise overrides.
- Simulate individual events or complete scenarios and export one floating-point WAV per recorder, JSON event metadata, and a CSV index for exported scenarios.
- Add worked examples for free-field propagation and ambient noise in the [E01](notebooks/E01_free_field_compact.ipynb) and [E02](notebooks/E02_ambient_noise_validation.ipynb) notebooks.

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
