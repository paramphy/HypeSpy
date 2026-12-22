# Installation

HyperSpecPy requires Python 3.11 or newer. Use a virtual environment to isolate its
dependencies.

## Install from source

```bash
git clone https://github.com/paramphy/HyperSpecPy.git
cd HyperSpecPy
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

Install the current source checkout:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

## Optional dependency groups

Install additional dependencies only when your workflow needs them:

```bash
python -m pip install -e ".[ml]"          # PCA, ICA, NMF, clustering and UMAP
python -m pip install -e ".[image]"       # scikit-image and OpenCV
python -m pip install -e ".[io]"          # h5py and tifffile
python -m pip install -e ".[interactive]" # napari and PyQt6
python -m pip install -e ".[dev,ml]"      # development tools and test dependencies
python -m pip install -e ".[docs]"        # documentation tools
python -m pip install -e ".[all]"         # all optional groups
```

## Verify the installation

```bash
python -c "import hyperspectralspy as hs; print(hs.__version__)"
```

## Install a published release

If a release is published on PyPI, it can be installed with:

```bash
python -m pip install hyperspectralspy
```

## Troubleshooting

If imports fail, check that the virtual environment is active and that the package was
installed with the same Python interpreter used to run your script:

```bash
python -m pip show hyperspectralspy
python -m pip --version
python --version
```

For ENVI loading errors, verify the header and binary filenames, data dimensions,
interleave, data type, byte order and header offset.
