# Historical data notices

This notice covers third-party audio embedded in the Git history of Simulok. The project retains that history. It applies to the excerpts and their associated waveform and spectrogram figures. The repository's MIT license covers Simulok's own software and documentation. See the [recording attribution and change log](simulok_data/DATA_LICENSES.csv) for clip IDs and exact source intervals, and the [notebook media notices](notebooks/README.md) for figures in the other notebooks and fully artificial examples.

## Recordings and changes

| Xeno-canto source | Recordist | License | Changes shown in the notebook |
| --- | --- | --- | --- |
| [XC1193267](https://xeno-canto.org/1193267), Common Chiffchaff (*Phylloscopus collybita*) | João Ferreira Tomás | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | Simulok extracted Raven selections 1, 10, and 22 from channel 0 of the 44.1 kHz stereo recording. The notebook displays mono 16-bit PCM WAV previews at the source sample rate without level normalization and plots spectrograms of the excerpts. |
| [XC1177598](https://xeno-canto.org/1177598), Tree Pipit (*Anthus trivialis trivialis*) | Walter Wallner | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | The recordist reported applying a 125 Hz low-cut filter. Simulok extracted Raven selections 1–5 from the 44.1 kHz mono recording (channel 0). The notebook displays mono 16-bit PCM WAV previews at the source sample rate without level normalization and plots the excerpts. |

Recording copyrights belong to the respective recordists. The previews and associated plots derived from these excerpts are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The [license text](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en#s5) includes the disclaimer of warranties. Preserve all notices supplied with the material, credit the recordist, link to the source and license, and indicate the changes when sharing. Redistribute adaptations in accordance with the ShareAlike terms. Sharing under this license is limited to NonCommercial purposes.

## Commits containing the excerpts

The file is `notebooks/audio_extraction.ipynb`. Each row lists every commit reachable from the audited remote branch heads that contains the indicated file version. The same embedded audio can occur in more than one version of the notebook. Follow the linked commits to view representative copies.

| Git blob prefix | Included media | Commits that contain this version |
| --- | --- | --- |
| `21e569bf` | XC1193267, three clips | [`58944158`](https://github.com/jongalon/simulok/blob/58944158d85449b240ea8c959004588dab663f12/notebooks/audio_extraction.ipynb), [`30c250a6`](https://github.com/jongalon/simulok/blob/30c250a66be357044363b59583e6fdbae6356e90/notebooks/audio_extraction.ipynb) |
| `f04a7a20` | XC1177598, five clips | [`b6bc48ad`](https://github.com/jongalon/simulok/blob/b6bc48ad9a2ce0edc87d8b927ebe07909908729b/notebooks/audio_extraction.ipynb) |
| `c6e4e761` | XC1177598, the same five clips | [`17079c6a`](https://github.com/jongalon/simulok/blob/17079c6af88911ae71ea475a2bde379581011db7/notebooks/audio_extraction.ipynb), `9ee880df`, `7e0ddf43`, `91f73258`, `fd84b080`, `96489697`, `c97d4bc6`, `8c72f3b5`, [`2e7a8cb7`](https://github.com/jongalon/simulok/blob/2e7a8cb72c808b123d2efcce137ca31edb8c5972/notebooks/audio_extraction.ipynb), `e78e85c0`, `a7a42351`, `0275a315`, `892a1644`, `f7d59934`, `c9e58133`, `d511ca05`, `5645e907`, `c868a5fd`, `70516a5c`, `7017f5fa`, `01328330`, `41a52fad`, `12394370` |

The audit checked 38 commits reachable from `origin/main` and `origin/feature/call-catalog-v1` on November 26, 2026. The feature branch is an ancestor of `main`. The 26 commits listed above contain eight unique third-party audio previews, identified by decoding embedded WAVs and matching them to local extracts. Two additional snapshots reachable only from local refs, `40f3325b` and `6ee70a3f`, contain the same five XC1177598 previews. The scope covers remote branch and tag refs and the available local refs.

## Remote branches and publication

| Remote branch at the audit | Recorded notices and follow-up |
| --- | --- |
| `main` at `12394370` | The tip already includes the license summary, notebook media notices, and recording CSV. Publish this historical notice and its README link with those files before changing visibility. |
| `feature/call-catalog-v1` at `2e7a8cb7` | This audited commit contains five XC1177598 previews and other real-audio figures. The follow-up changes add a branch-local notebook media notice and a link from its README. Include both files in the branch's publication commit. |

### Assessment under CC BY-NC-SA 4.0

The README, historical index, and recording CSV provide a reasonable attribution route for readers entering through the current repository root. They identify the recordists, sources, changes, and license of the adapted outputs. Section 3(a)(2) allows a link when that is reasonable for the medium and context. For release notes, project pages, or other project-controlled links to historical media, link the applicable notice alongside the media. Include the notice with any standalone notebook, rendered output, or snapshot the project distributes. This assessment assumes the release of the recordings is NonCommercial as defined by the license. [License definitions and conditions](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en#s3)

**Open legal question.** Older GitHub commit links, raw notebook URLs, and automatic archives of historical commits may show or deliver the notebook without the current attribution files. A later commit can improve discoverability but cannot put the notice inside an old snapshot. Whether a central notice is sufficiently connected to those direct-access routes for publication of the full history remains uncertain. Seek institutional legal review of those routes and the NonCommercial release context before changing visibility. The current notice does not retroactively alter any historical snapshot. [GitHub permanent links](https://docs.github.com/en/repositories/working-with-files/using-files/getting-permanent-links-to-files) · [GitHub source archives](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives)

## Local paths in saved outputs

Before cleanup, saved text outputs displayed a Windows account name, the layout of the checkout, or per-run temporary directory names. The cleanup replaces checkout paths with repository-relative paths and temporary paths with a `<temp>` placeholder. It preserves notebook source, numerical results, figures, and audio. The table records the original cell locations in `main`, counted from 1 including Markdown cells.

| Notebook under `notebooks/` | Cells | Path family |
| --- | --- | --- |
| `E01_free_field_compact.ipynb` | 3, 5, 7, 13 | Local repository root and paths under `outputs/E01_outputs/` |
| `E02_ambient_noise_validation.ipynb` | 2, 6, 10, 12 | Paths under `outputs/E01_outputs/` and `outputs/E02_outputs/` |
| `archive/01_call_usage.ipynb` | 6 | `C:/Users/<account>/AppData/Local/Temp/<run>/example_call.wav` |
| `archive/02_call_catalog_usage.ipynb` | 3, 4, 5 | `C:/Users/<account>/AppData/Local/Temp/<run>/` with example catalog and file paths |
| `archive/03_build_real_call_catalog_old.ipynb` | 1, 3, 7 | Local repository root, selected call WAVs and annotations, and catalog paths |
| `archive/validate_audio_preparation.ipynb` | 2 | Prepared validation catalog path |
| `build_real_call_catalog.ipynb` | 6 | Original catalog path |
| `build_real_calls_v2.ipynb` | 1 | Prepared catalog path |
| `prepare_catalog_examples.ipynb` | 4, 6 | Source and example catalog paths |
| `scenario_examples.ipynb` | 5, 19 | Prepared catalog and scenario JSON paths |

The feature branch cleanup covers `archive/01_call_usage.ipynb`, `archive/02_call_catalog_usage.ipynb`, `archive/03_build_real_call_catalog_old.ipynb`, and `build_real_call_catalog.ipynb`.

The historical review examined notebook source and saved text outputs across 40 reachable commits and 32 distinct notebook path and blob pairs. All 51 detected historical path occurrences in saved outputs were checkout or temporary directory paths. A pattern-based review found no credential indicators in the text reviewed and no indicators of additional sensitive personal information in those paths. The review excluded image pixels, audio metadata, and material outside the scanned notebook text and available refs. Earlier commits retain their original paths, including the Windows account name. Consider that residual exposure when deciding whether to publish the full history.
