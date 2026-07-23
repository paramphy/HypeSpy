# Frequently Asked Questions

## What file formats are currently supported?

HyperspectralSpy currently supports ENVI hyperspectral datasets.

Support for additional formats will be added in future releases.

---

## Why does HyperspectralSpy use a `HyperspectralCube` object?

The `HyperspectralCube` combines image data, metadata, visualization, preprocessing, analysis, and statistics into a single object.

This makes workflows easier to understand, maintain, and reproduce.

---

## Is HyperspectralSpy intended for remote sensing?

Yes.

Although the project was originally developed with laboratory hyperspectral imaging in mind, the library is designed to be general enough for many hyperspectral imaging applications, including:

- Materials science
- Remote sensing
- Biomedical imaging
- Agriculture
- Food science
- Environmental monitoring

---

## Does HyperspectralSpy support machine learning?

Yes.

The library includes dimensionality reduction and clustering methods and is designed to integrate naturally with machine learning workflows.

Future versions will include additional machine learning utilities.

---

## Can I use my own NumPy arrays?

Yes.

The `HyperspectralCube` is built on top of NumPy arrays, making it straightforward to integrate existing datasets.

---

## Is the library open source?

Yes.

HyperspectralSpy is released under the MIT License.

---

## How can I contribute?

See the **Contributing** page for information about development, testing, and submitting pull requests.

---

## How do I report a bug?

Please open an issue on the project's GitHub repository and include:

- HyperspectralSpy version
- Python version
- Operating system
- Minimal reproducible example
- Error message

---

## Where can I find the API documentation?

The complete API Reference is automatically generated from the source code and is available through the documentation website.

---

## Is HyperspectralSpy stable?

The project is currently under active development.

The public API may evolve before the first stable release, although we aim to minimize breaking changes.

---

## I found something confusing in the documentation.

Documentation improvements are always welcome.

Please open an issue or submit a pull request with your suggested changes.