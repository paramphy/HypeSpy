# Contributing

Contributions to HyperSpecPy are welcome, including bug reports, scientific validation,
documentation, examples and code.

## Development environment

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

Install development and machine-learning dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ml]"
```

## Run checks

```bash
pytest
ruff check src tests
black --check src tests
```

To run a focused test module:

```bash
pytest tests/unit/test_cube.py
```

## Documentation

Documentation is written with MkDocs Material and mkdocstrings.

```bash
python -m pip install -e ".[docs]"
mkdocs serve
mkdocs build --strict
```

Update the relevant user-guide or API page when public behaviour changes. Check local
links and code examples before submitting a pull request.

## Scientific changes

For scientific algorithms, please include:
- A description of the physical or mathematical assumptions.
- Tests for numerical behaviour and edge cases.
- Units and definitions for returned quantities.
- References where the method is based on published work.
- A note on whether the change alters existing numerical results.

Avoid changing established scientific defaults as part of unrelated refactoring.

## Pull requests

Keep pull requests focused. Include a concise description, test evidence and any relevant
plots or numerical comparisons. Do not include raw experimental data unless it is
appropriately licensed and necessary for the test.
