# CuS–ZnS research workflows

Research-specific scripts and the shared sample configuration are kept here, separate
from the reusable `hyperspectralspy` package.

- `config.yaml`: sample geometry, acquisition, reflectance scaling, ROI and analysis settings.
- `cus_zn_analysis_hyperspectralspy_only.py`: analysis using the public package APIs.
- `cus_zn_complete_analysis.py`: comprehensive standalone analysis workflow.
- `examples/`: focused clustering, derivative, similarity, line-ROI, PCA and related scripts.

Run from the repository root so relative input-data and output paths in the YAML retain
their original meaning. For example:

```bash
python research/cus_zn/cus_zn_analysis_hyperspectralspy_only.py
python research/cus_zn/examples/cus_zn_clustering_analysis.py
python research/cus_zn/examples/cus_zn_spectral_derivative_test.py
python research/cus_zn/examples/cus_zn_spectral_similarity_test.py
```

The scripts that use the shared YAML resolve it relative to this directory. The comprehensive
workflow expects a separate `config_cus_zn_master.yaml` (not included); provide it with
`--config`.

These workflows are research applications, not part of the package's public API. The
scientific methods and analysis settings are retained.
