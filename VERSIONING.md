# Simulok — Software Versioning Policy

- **Date** · November 27, 2026
- **Repository** · `jongalon/simulok`
- **Planned initial version** · `0.1.0`
- **Status at approval** · Policy approved. Implementation pending.

## 1. Standards

Simulok follows the criteria of Semantic Versioning (SemVer 2.0.0) and uses canonical PEP 440 version identifiers for Python packages.

- [Semantic Versioning 2.0.0](https://semver.org/)
- [PEP 440](https://peps.python.org/pep-0440/)

## 2. Primary source for the package version

`pyproject.toml` is the primary source for the package version.

When preparing a release, ensure that the version is consistent across the following:

- `pyproject.toml`.
- Package metadata.
- `CITATION.cff`.
- `CHANGELOG.md`.
- The Git tag.
- The GitHub Release.
- The distribution artifacts.

Version management is initially manual.

## 3. Initial development (0.x.x)

During initial development, use the following increments.

- PATCH for backward-compatible bug fixes and documentation improvements.
- MINOR for new features, incompatible changes, and deliberate changes to scientific models.
- MAJOR is reserved for establishing the first stable public API in version `1.0.0`.

A version bump is unnecessary after each commit.

## 4. Versioning from 1.0.0 onward

Once Simulok has a stable public API, use the following increments.

- MAJOR for changes that break public contracts.
- MINOR for backward-compatible new features and deprecations.
- PATCH for backward-compatible fixes.

Evaluate scientific changes against the documented contracts as well as interface compatibility.

## 5. Scientific changes

Distinguish among three types of scientific change.

- A backward-compatible correction to the implementation of an existing scientific model requires PATCH.
- A deliberate change to a scientific model requires MINOR during initial development.
- A change that breaks a stable public contract requires MAJOR from `1.0.0` onward.

Explicitly document changes that affect scientific results, regardless of the version increment.

A PATCH update may change a simulation's numerical results.

## 6. Prereleases

Use prereleases only when there is a need for distribution or evaluation.

- Alpha `0.2.0a1`.
- Beta `0.2.0b1`.
- Release candidate `0.2.0rc1`.
- Final release `0.2.0`.

A release may skip stages.

## 7. Branch strategy

| Branch | Purpose |
| --- | --- |
| `main` | Primary branch for validated development. |
| `feature/*` | New features. |
| `experiment/*` | Evaluations and experimental models. |
| `fix/*` | Fixes that require independent development. |
| `maintenance/*` | Maintenance of earlier versions when justified. |

The branch strategy uses no permanent `develop` branch.

Direct commits to `main` are allowed for minor, low-risk changes.

Use pull requests to integrate significant architectural, functional, or scientific changes.

Create maintenance branches only for a specific need.

## 8. Tags and releases

Use annotated tags with the `v` prefix.

- `v0.1.0`
- `v0.2.0b1`
- `v0.2.0rc1`
- `v0.2.0`

Document formal versions through GitHub Releases.

Use PyPI to distribute selected releases.

Keep published tags at their original commits. Never silently replace the artifacts of a published release.

## 9. Changelog

Maintain `CHANGELOG.md` manually using the Keep a Changelog conventions. [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/)

Use these categories.

- Added.
- Changed.
- Deprecated.
- Removed.
- Fixed.
- Security.
- Scientific impact.

Scientific impact is a Simulok-specific extension.

Use an `Unreleased` section to record notable changes during development.

## 10. Schema versioning

Persistence schema versions are independent of the package version. This applies to the following schemas.

- Catalog schema.
- Scenario schema.
- Results schema.

A Simulok package update may leave its schemas unchanged.

## 11. Benchmark independence

Simulok is exclusively an acoustic simulation tool.

Building, organizing, evaluating, publishing, and versioning benchmarks are external responsibilities.

Benchmark identifiers and versions are managed externally. Dataset versioning conventions are also determined externally.

## 12. Simulation traceability

Simulok must provide enough information to identify and reproduce its simulations, including the following where applicable.

- Package version.
- Schema versions.
- Simulation configuration.
- Acoustic models used.
- Random seeds.
- Identity and integrity of the input data.

Recording the development commit, the complete computing environment, experimental protocols, and benchmark manifests are external responsibilities.

Review existing persistence mechanisms before introducing new metadata to avoid redundancy.

Any new storage format remains outside the current approval.

## 13. Release criteria

A version is ready for release when all of the following conditions are met.

- The planned features are implemented.
- Automated tests pass.
- Affected scientific models have been validated.
- Documentation is up to date.
- The changelog records notable changes.
- Version numbers are consistent.
- The package builds and installs successfully.
- The project meets the legal and privacy conditions.
- The release commit is identified and the working tree is clean.

## 14. Conditions for reaching 1.0.0

The first stable version requires all of the following.

- A defined, documented, and sufficiently stable public API.
- An architecture with no fundamental redesigns planned in the near term.
- Scientific models validated within their domains of application.
- Documented schemas and an established compatibility policy.
- Adequate traceability mechanisms.
- A working installation and examples for external researchers.
- The ability to commit to compatibility.

A release can leave backlog items open and acoustic models unimplemented. A GUI and a specific test count are optional.

## 15. Implementation

Implementing this policy requires explicit authorization from the developer.

Policy approval grants no authorization to create tags, publish GitHub Releases, distribute the package on PyPI, or change repository visibility.
