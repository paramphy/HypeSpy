# Contributing

Thank you for your interest in contributing to HyperspectralSpy!

HyperspectralSpy is an open-source project that aims to provide a modern, extensible, and scientifically rigorous framework for hyperspectral image analysis. Contributions of all kinds are welcome, including bug reports, feature requests, documentation improvements, and code contributions.

---

## Ways to Contribute

There are many ways to help improve the project.

- Report bugs
- Suggest new features
- Improve documentation
- Add tutorials or examples
- Implement new algorithms
- Improve test coverage
- Optimize performance
- Review pull requests

Every contribution, regardless of size, helps improve the library.

---

## Development Setup

Clone the repository:

```bash
git clone https://github.com/<your_username>/HyperspectralSpy.git

cd HyperspectralSpy
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

=== "Windows"

    ```powershell
    .venv\Scripts\activate
    ```

=== "Linux / macOS"

    ```bash
    source .venv/bin/activate
    ```

Install the package in editable mode:

```bash
pip install -e ".[dev]"
```

---

## Running the Tests

Before submitting a pull request, ensure that all tests pass.

```bash
pytest
```

To check code coverage:

```bash
pytest --cov=src/hyperspectralspy
```

---

## Code Style

HyperspectralSpy follows a consistent coding style.

Before committing changes, run:

```bash
ruff check .

black .
```

---

## Documentation

Documentation is written using **MkDocs Material**.

To preview the documentation locally:

```bash
mkdocs serve
```

The documentation is automatically generated from source code docstrings wherever possible using `mkdocstrings`.

---

## Pull Requests

When submitting a pull request:

- Keep changes focused on a single feature or bug fix.
- Write clear commit messages.
- Add tests for new functionality.
- Update documentation where necessary.
- Ensure all tests pass.

---

## Reporting Bugs

When reporting a bug, please include:

- Python version
- Operating system
- HyperspectralSpy version
- Minimal reproducible example
- Full error message

---

## Feature Requests

Feature requests are welcome.

When proposing a new feature, please describe:

- The scientific problem it solves
- Why it belongs in HyperspectralSpy
- Any relevant literature or references
- A possible API design (if applicable)

---

## Community Guidelines

We strive to maintain a friendly, respectful, and inclusive community.

Please be constructive, respectful, and patient when interacting with other contributors.

---

## Thank You

Open-source software exists because of community contributions.

Thank you for helping make HyperspectralSpy better.