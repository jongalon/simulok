# Notebooks

Start with [Collection and CallCatalog](collection_and_call_catalog.ipynb) for a self-contained example with synthetic inputs.

The [scenario and simulation configuration notebook](scenario_and_simulation_config.ipynb) sets up four recorders and two biological sources, validates the session inputs, and plots the geometry and emission timeline.

The [continuous session notebook](continuous_session.ipynb) renders four synchronized recordings and explains the emission and arrival tables.

The [kiwi catalog notebook](kiwi_seed23_call_catalog.ipynb) uses the local `Kiwi_test_seed23` collection. Set `input_root` to its location to build the catalog. The default points to `local/Kiwi_test_seed23` in the checkout. The notebook selects eight Raven-annotated calls from three individuals and saves the prepared catalog under `simulok_data/catalogs/kiwi_seed23_f1-f3/`. Git ignores the generated catalog. To review an existing catalog, run the configuration, verification, and plot cells.

The [scientific validation notebook](scientific_validation.ipynb) checks preparation, propagation, timing, noise, and encoding on a controlled synthetic scene.

## Archived notebooks

The [archive index](archive/README.md) lists the Simulok 0.2.0 examples and earlier drafts. It also links to the published 0.2.0 tree.

## Notebook media notices

The [MIT License](../LICENSE) applies to the original notebook code and documentation. The following notices apply to the media shown in notebook outputs.

### Xeno-canto excerpts

The audio previews and associated waveform and spectrogram plots in [audio_extraction.ipynb](archive/audio_extraction.ipynb) are derived from [Walter Wallner, XC1177598](https://xeno-canto.org/1177598), *Anthus trivialis trivialis*. Xeno-canto lists an upstream 125 Hz low-cut filter applied by the recordist. Simulok extracted Raven selections 1–5 from channel 0 of the 44.1 kHz source and displayed the excerpts as 16-bit PCM WAV previews without level normalization. The previews and their associated plots are provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

The same attribution applies to the Tree Pipit preview outputs at `b6bc48a` and `17079c6` and their later copies. Earlier versions at `5894415` and `30c250a` show excerpts and associated plots from [João Ferreira Tomás, XC1193267](https://xeno-canto.org/1193267), *Phylloscopus collybita*, also under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Simulok extracted the three displayed excerpts (Raven selections 1, 10, and 22) from channel 0 of the stereo source at 44.1 kHz and displayed them as 16-bit PCM WAV previews without level normalization.

The following notebook figures also show material derived from Xeno-canto recordings. The source credits and CC BY-NC-SA 4.0 terms in the [attribution table](../simulok_data/DATA_LICENSES.csv) apply to the real-audio panels.

| Notebook | Source and changes shown |
| --- | --- |
| [Catalog preparation](archive/prepare_catalog_examples.ipynb) | David Boyle, [XC666024](https://xeno-canto.org/666024), as extracted and after resampling to 192 kHz and level normalization. |
| [Audio preparation validation](archive/validate_audio_preparation.ipynb) | David Boyle, [XC666024](https://xeno-canto.org/666024), resampled to 192 kHz and normalized to a fixed active RMS target of 0.1. |
| [Propagation examples](archive/propagation_sine_and_real_examples.ipynb) | João Ferreira Tomás, [XC1163361](https://xeno-canto.org/1163361), prepared at 192 kHz and shown before and after free-field propagation. |
| [Noise examples](archive/noise_examples.ipynb) | João Ferreira Tomás, [XC1193267](https://xeno-canto.org/1193267), prepared with global RMS normalization and plotted alongside added synthetic noise. |
| [Simulation examples](archive/simulation_examples.ipynb) | João Ferreira Tomás, [XC1193267](https://xeno-canto.org/1193267), used for the plotted S001 event with resampling, level normalization, free-field propagation, and synthetic white Gaussian noise. |

The catalog labels XC666024 as *Apteryx maxima*. The original recording page uses *Apteryx haastii*. The attribution table preserves both names and records the original Xeno-canto label in `source_species`.

If simulated media contains Xeno-canto excerpts, credit the recordist, link to the source and license, and describe the changes. Apply the ShareAlike terms to outputs that constitute adapted material. When redistributing a notebook or its outputs separately, include the relevant notice with that copy.

### Fully artificial audio

The reference chirp in [E01_free_field_compact.ipynb](archive/E01_free_field_compact.ipynb) and the three noisy simulated audio previews in [E02_ambient_noise_validation.ipynb](archive/E02_ambient_noise_validation.ipynb) are generated from a synthetic chirp and, in E02, synthetic white Gaussian noise. Simulok provides these audio examples under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) to the extent that applicable rights exist. Credit Simulok (Universidad de Antioquia) and identify the source notebook when sharing.
