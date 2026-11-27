# Simulok — Versioning Decision Matrix

| Change in Simulok | During 0.x.x | From 1.0.0 onward |
| --- | --- | --- |
| Spelling correction | PATCH | PATCH |
| Documentation correction | PATCH | PATCH |
| WAV export fix | PATCH | PATCH |
| RMS calculation fix | PATCH | PATCH |
| Numerical correction to attenuation | PATCH | PATCH |
| Optimization that preserves contracts | PATCH | PATCH |
| Addition of optional denoising | MINOR | MINOR |
| Optional fractional delays | MINOR | MINOR |
| New noise models | MINOR | MINOR |
| New optional propagation models | MINOR | MINOR |
| Change to the default acoustic model | MINOR | Depends on compatibility |
| Change to the default normalization | MINOR | Depends on compatibility |
| Backward-incompatible redesign of `Call` | MINOR | MAJOR |
| Backward-incompatible redesign of `CallCatalog` | MINOR | MAJOR |
| Backward-incompatible change to a public schema | MINOR | MAJOR |
| Deprecation of a public function | MINOR | MINOR |
| Removal of a public function | MINOR | MAJOR |
| New demonstration notebooks | PATCH | PATCH |

Documentation PATCH increments apply to documentation-only releases. A release is unnecessary for each individual documentation change.

## Scientific considerations

| Type of change | During 0.x.x | From 1.0.0 onward | Scientific consideration |
| --- | --- | --- | --- |
| Backward-compatible bug fix | PATCH | PATCH | Document it if it alters scientific results. |
| Backward-compatible new feature | MINOR | MINOR | Document it if it introduces new scientific behavior. |
| Backward-incompatible API change | MINOR | MAJOR | Document incompatibilities and migration. |
| Backward-incompatible schema change | MINOR | MAJOR | Document compatibility and data migration. |
| Deliberate change to a scientific model | MINOR | Depends | Document the relevant scientific effect. |
| Documentation or demonstration notebooks | PATCH | PATCH | A Scientific impact entry is required only if conclusions or protocols change. |

## Examples of version increments

| Increment | Current version | New version |
| --- | --- | --- |
| PATCH | `0.1.0` | `0.1.1` |
| MINOR | `0.1.0` | `0.2.0` |
| PATCH | `1.3.2` | `1.3.3` |
| MINOR | `1.3.2` | `1.4.0` |
| MAJOR | `1.3.2` | `2.0.0` |

From `1.0.0` onward, a scientific change that breaks documented behavior may require MAJOR even if function signatures remain unchanged. Classification depends on which public contracts Simulok defines.
