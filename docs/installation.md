# Installation

HypeSpy requires Python 3.11 or newer. Use a virtual environment to isolate its
dependencies.

## Install from PyPI

Once the first release is published, install the core package with:

```bash
python -m pip install --upgrade hypespy
```

Install optional features with extras:

```bash
python -m pip install "hypespy[ml]"
python -m pip install "hypespy[image]"
python -m pip install "hypespy[io]"
python -m pip install "hypespy[interactive]"
```

The `all` extra installs all optional groups, including development and documentation
tools. It is large and is generally not recommended for normal users.

## Install from source

To use the latest repository state before a PyPI release, clone the source:

```bash
git clone https://github.com/paramphy/HypeSpy.git
cd HypeSpy
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install the package:

```bash
python -m pip install --upgrade pip
python -m pip install .
```

For development, use editable installation:

```bash
python -m pip install -e ".[dev,ml]"
```

## Optional dependency groups

| Extra | Adds |
|---|---|
| `ml` | scikit-learn and UMAP for decomposition and clustering |
| `image` | scikit-image and OpenCV |
| `io` | h5py and tifffile |
| `interactive` | napari and PyQt6 |
| `dev` | pytest, coverage, Ruff, Black, mypy, build and twine |
| `docs` | MkDocs, Material theme, mkdocstrings and Markdown extensions |
| `all` | All optional groups |

## Verify the installation

```bash
python -c "import hypespy as hs; print(hs.__version__)"
```

## Troubleshooting

Check that the environment is active and that installation and execution use the same
Python interpreter:

```bash
python -m pip show hypespy
python -m pip --version
python --version
```

For ENVI loading errors, verify the header and binary filenames, dimensions, interleave,
data type, byte order and header offset.

> **Release status:** the repository is being prepared for its first PyPI upload.
> Until the release is published, use the source-install instructions above.
