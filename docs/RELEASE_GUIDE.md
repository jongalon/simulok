# Simulok — Release Management Guide

## 1. During development

- Work directly on `main` for minor changes.
- Create separate branches for significant changes.
- Write descriptive commits.
- Run automated tests.
- Validate changes to scientific models.
- Record notable changes in `CHANGELOG.md` under `Unreleased`.
- Use pull requests when appropriate.

The following example creates a feature branch.

```powershell
git switch main
git pull
git switch -c feature/denoising
```

## 2. Prepare a release

Determine the version increment from the nature of the changes.

Update the following files.

- `pyproject.toml`.
- `CITATION.cff`.
- `CHANGELOG.md`.

Document relevant scientific changes under `Scientific impact`.

Check that the documentation and metadata are consistent.

## 3. Run preliminary validation

Activate the project environment and run the automated tests.

```powershell
conda activate simulok
python -m pytest
```

Run the scientific validations specific to the components that changed. A preliminary build is optional and can help detect packaging issues early.

## 4. Commit the release preparation

The following hypothetical example prepares release `0.2.0`.

```powershell
git status
git diff

git add pyproject.toml CITATION.cff CHANGELOG.md
git commit -m "chore: prepare release 0.2.0"
git push origin main
```

Include the files that were actually changed for the release.

## 5. Identify the release commit and validate the final artifacts

```powershell
git status
git rev-parse HEAD
git log -1
$releaseCommit = (git rev-parse HEAD).Trim()
```

Confirm that the working tree is clean and record the full SHA of the selected release commit. Before creating the tag, build the final wheel and source distribution from a clean checkout of that exact commit using the project's current build procedure.

Run the automated tests and the applicable scientific validations against the selected commit. Inspect the wheel and source distribution and verify that the package installs in an isolated environment. Check the version in that environment using the installed package metadata.

```python
from importlib.metadata import version

print(version("simulok"))
```

If a correction is needed, select the corrected commit and build and validate its artifacts before tagging. Keep the validated artifacts for the GitHub Release and PyPI distribution, as applicable.

## 6. Create the tag

Create the annotated tag only after final validation and explicit release approval. Point the tag at the recorded SHA and verify its target before pushing it.

```powershell
git tag -a v0.2.0 $releaseCommit -m "Simulok 0.2.0"
git show v0.2.0
git rev-parse "v0.2.0^{commit}"
```

Confirm that the resolved SHA matches `$releaseCommit`. Then push the tag and verify it on the remote.

```powershell
git push origin v0.2.0
git ls-remote --tags origin
```

## 7. Create the GitHub Release

On GitHub, follow these steps.

1. Open Releases.
2. Create a release.
3. Select the corresponding tag.
4. Set the release title.
5. Add the release notes.
6. Attach the artifacts validated in step 5, if applicable.
7. Publish the release.

GitHub automatically generates a repository archive. The Python source distribution is the separately built package artifact.

## 8. Distribute through PyPI

Once distribution is authorized, follow these steps.

- Verify that the package name is available.
- Configure the authorized publishing mechanism.
- Distribute the artifacts already validated in step 5.
- Verify installation of the published version.

The following command illustrates that installation check.

```powershell
python -m pip install simulok==0.2.0
```

The specific PyPI setup will be defined before the first distribution.

## 9. Fix issues after release

Keep the published version intact. Prepare a new release based on the nature of the change.

If the project contains experimental features that should be excluded from distribution, create a maintenance branch from the corresponding tag.

## 10. Reproduce earlier experiments

Record the following outside Simulok.

- Simulok version.
- Full commit SHA.
- Whether the working tree was clean.
- Computing environment.
- Experimental configurations.
- Input data and their content hashes.
- Random seeds.
- Schema versions.
- Integrity of the generated files.

Matching Simulok versions alone can still yield different scientific results.

## Warning

All publishing commands in this guide are illustrative.

Running them requires an explicit release decision and compliance with the project's legal, technical, and privacy conditions.
