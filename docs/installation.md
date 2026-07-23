# Installation

HyperspectralSpy supports **Python 3.11** and newer.

The library is distributed through the Python Package Index (PyPI) and can be installed using `pip`.

---

## Requirements

Before installing HyperspectralSpy, ensure that you have:

- Python 3.11 or newer
- pip
- A virtual environment (recommended)

You can verify your Python version by running:

```bash
python --version
```

---

## Create a Virtual Environment (Recommended)

Creating a virtual environment keeps project dependencies isolated.

=== "Windows"

    ```powershell
    python -m venv .venv

    .venv\Scripts\activate
    ```

=== "Linux / macOS"

    ```bash
    python3 -m venv .venv

    source .venv/bin/activate
    ```

---

## Install from PyPI

Install the latest released version:

```bash
pip install hyperspectralspy
```

---

## Install from Source

If you would like to contribute or use the latest development version:

```bash
git clone https://github.com/<your_username>/HyperspectralSpy.git

cd HyperspectralSpy

pip install -e .
```

Editable installation (`-e`) allows your local code changes to be reflected immediately without reinstalling the package.

---

## Verify the Installation

Start a Python interpreter:

```python
import hyperspectralspy as hs

print(hs.__version__)
```

If no errors occur, the installation was successful.

---

## Optional Development Dependencies

If you plan to contribute to HyperspectralSpy, install the development dependencies:

```bash
pip install -e ".[dev]"
```

These include tools used during development such as:

- pytest
- Ruff
- Black
- MkDocs
- mkdocstrings

---

## Troubleshooting

### ImportError

If Python cannot import HyperspectralSpy:

- Verify that your virtual environment is activated.
- Confirm that the package is installed using:

```bash
pip show hyperspectralspy
```

---

### Incorrect Python Version

If multiple Python versions are installed, ensure that `pip` corresponds to the same Python interpreter:

```bash
python -m pip install hyperspectralspy
```

---

## Next Steps

Once HyperspectralSpy is installed, continue with the **Quick Start** guide to load your first hyperspectral dataset and explore the core workflow.

!!! warning

    Python versions older than 3.11 are not officially supported.