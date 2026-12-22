Based on everything we've built over the past few weeks, here's the roadmap I would follow to take HyperspectralSpy from a working library to a polished v0.1 release.

Phase 1 — Stabilize the Core (Highest Priority)
1. Get all tests passing
 Fix all failing tests.
 Update tests that relied on the old 20×30×10 benchmark.
 Ensure GitHub Actions passes on Linux, Windows, and macOS.
 Check code coverage (>90% is a good target).
2. Review the API

Perform one complete API review.

 Ensure naming consistency.
 Verify return types.
 Standardize parameter names.
 Check default values.
 Remove duplicate functionality.
 Remove unused internal functions.
3. Improve Error Handling
 Consistent exceptions.
 Helpful error messages.
 Parameter validation everywhere.
 File validation.
 Metadata validation.
Phase 2 — Documentation
README
 Installation
 Quick Start
 Loading data
 Visualization
 Preprocessing
 Statistics
 PCA
 ICA
 NMF
 Clustering
 Saving
 Contributing
API Documentation

Every public class should have

 Description
 Parameters
 Returns
 Raises
 Examples
Tutorials

Create notebooks

examples/

01_loading.ipynb

02_visualization.ipynb

03_preprocessing.ipynb

04_statistics.ipynb

05_pca.ipynb

06_nmf.ipynb

07_clustering.ipynb

08_complete_workflow.ipynb
Phase 3 — Benchmark Suite

You've already started this.

Complete it.

Benchmark dataset
 RGB preview
 Label image
 Material library
 Metadata JSON
 Generator script
Scientific validation tests
PCA
 Explained variance
 Shape
 Reconstruction
ICA
 Component recovery
 Correlation
NMF
 Endmember recovery
KMeans
 Adjusted Rand Index
Agglomerative
 ARI
Spectral Clustering
 ARI
Gaussian Mixture
 ARI
DBSCAN
 Noise detection
 Cluster discovery
Phase 4 — Performance

Profile the library.

Use

cProfile

line_profiler

memory_profiler

Look for bottlenecks.

Especially

 ENVI loading
 PCA
 NMF
 Visualization
 RGB generation
Phase 5 — CI/CD

Improve GitHub Actions.

 Linux
 Windows
 macOS

Run

 pytest
 Ruff
 Black
 Coverage

Automatically

 Build package
 Publish docs
 Publish wheels
Phase 6 — Package Quality
 pyproject.toml review
 License
 AUTHORS
 CHANGELOG
 CITATION.cff
 CONTRIBUTING.md
 Code of Conduct
Phase 7 — Publish
TestPyPI
pip install hyperspectralspy

Verify installation.

PyPI

Release

v0.1.0
GitHub Release

Include

Release notes
Examples
Changelog
Phase 8 — Website

Either

MkDocs

or

Sphinx

Include

Tutorials
API
Gallery
Examples
Phase 9 — Future Features (v0.2+)
IO
 HDF5
 NetCDF
 HDF4
 TIFF
 MATLAB
 Zarr
Visualization
 Interactive spectra
 Linked plots
 Dashboards
 False-color composites
Preprocessing
 SNV
 MSC
 Continuum removal
 Baseline correction
 Denoising
Analysis
 UMAP
 t-SNE
 Hierarchical PCA
 Vertex Component Analysis
 PPI
 SAM
 SID
 RX anomaly detection
Machine Learning
 Classification
 Regression
 Segmentation
 Active learning
 Deep learning interface
Self-Driving Lab Features
 NOMAD integration
 Metadata validation
 FAIR export
 Workflow tracking
 Experiment versioning
Phase 10 — Research Applications

Use HyperspectralSpy in your own research to validate it on real data.

 CZTS combinatorial thin films
 Reflection spectroscopy
 Phase boundary detection
 Defect detection
 Clustering of synthesis libraries
 Correlation with XRD
 Correlation with SEM/EDS
 ML feature extraction
 Automated materials exploration pipeline
 NOMAD-compatible FAIR datasets
Long-Term Vision (v1.0)
Core Library
Stable, well-tested API.
Scientific Benchmark Suite
Deterministic synthetic benchmark with quantitative validation.
Documentation
Complete API docs and example notebooks.
Performance
Efficient enough for large hyperspectral datasets.
Community Standards
CI/CD, packaging, contribution guidelines, and citation support.
Research Validation
Demonstrated on real hyperspectral datasets from automated materials experiments.

This roadmap takes the project from a functional Python package to a mature, research-grade library that others can confidently use and contribute to.