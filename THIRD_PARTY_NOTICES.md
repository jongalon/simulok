# Third-party notices

This inventory covers the direct dependencies and build backend declared in [pyproject.toml](pyproject.toml), plus the native audio library used by SoundFile. The versions shown were inspected in the Windows Conda `simulok` environment with Python 3.11. They describe the installed artifacts and do not pin future installations. Dependency distributions can have additional notices for components they bundle.

| Dependency (inspected version) | Role | Upstream project and license | Distribution notes |
| --- | --- | --- | --- |
| NumPy (2.4.6) | Runtime. Arrays and numerical operations for signals and simulations. | [Project](https://numpy.org/) · [BSD-3-Clause and bundled notices](https://github.com/numpy/numpy/blob/v2.4.6/LICENSE.txt) | The installed distribution also declares 0BSD, MIT, Zlib, and CC0-1.0 in its metadata. The distribution's own notices apply to bundled components. |
| SciPy (1.16.3) | Runtime. Signal processing, including polyphase resampling. | [Project](https://scipy.org/) · [BSD-3-Clause](https://github.com/scipy/scipy/blob/v1.16.3/LICENSE.txt) | The installed distribution carries additional notices for bundled components. |
| SoundFile (0.14.0) | Runtime. Audio I/O and metadata inspection. | [Project and 0.14.0 documentation](https://pypi.org/project/soundfile/0.14.0/) · [BSD-3-Clause](https://github.com/bastibe/python-soundfile/blob/master/LICENSE) | SoundFile's Python code and the native libsndfile library have separate licenses. |
| Matplotlib (3.11.2) | Runtime. Visualization of acoustic signals, geometry, and simulations. | [Project](https://matplotlib.org/) · [PSF-based Matplotlib license and bundled notices](https://matplotlib.org/3.11.2/project/license.html) | Modified versions of Matplotlib that are made available to others must include a brief summary of the changes, per its license. |
| pytest (9.2.0) | Development. Test runner and assertions. | [Project](https://docs.pytest.org/) · [MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) | Installed through the optional `dev` extra. |
| ipykernel (7.4.0) | Development. Python kernel for running notebooks. | [Project](https://ipykernel.readthedocs.io/) · [BSD-3-Clause](https://github.com/ipython/ipykernel/blob/main/LICENSE) | Installed through the optional `dev` extra. |
| setuptools (84.2.1) | Build. Backend for the wheel and source distribution. | [Project](https://setuptools.pypa.io/) · [MIT](https://github.com/pypa/setuptools/blob/main/LICENSE) | Installed in the build environment. |
| libsndfile (1.2.2) | Runtime via SoundFile. Native audio format support. | [Project](https://libsndfile.github.io/libsndfile/) · [LGPL-2.1-or-later](https://github.com/libsndfile/libsndfile/blob/1.2.2/COPYING) | The inspected SoundFile distribution includes `_soundfile_data/libsndfile_x64.dll` and its `COPYING` notice. Depending on the platform and SoundFile distribution, libsndfile may instead be provided by the system. |

The Simulok wheel and source distribution contain Simulok code and package files. Dependency packages and native libraries are installed separately, including any libsndfile binary distributed by SoundFile. Anyone who bundles dependencies with Simulok should retain the applicable upstream notices. A distribution that incorporates libsndfile must also meet the LGPL terms for that binary, including the applicable source availability and library replacement provisions.

For recording and dataset terms, see the [recording attribution](simulok_data/DATA_LICENSES.csv) and [notebook media notices](notebooks/README.md).
