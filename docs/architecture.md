# Software architecture

The installable library lives in `src/hyperspectralspy/`. Its main areas are:

- `core/`: hyperspectral cube data model.
- `io/`: readers, format models and IO errors.
- `preprocessing/`: spectral and geometric transformations.
- `analysis/`: statistics, decomposition, clustering, derivatives, bandgap and thickness.
- `spatial/`: spatial ROI and mask operations.
- `visualization/`: plotting and image rendering.
- `utils/`: supporting utilities.

The public import remains `import hyperspectralspy as hs`. Public module names and
scientific algorithms are not being changed in this architecture pass.

Research applications live outside the package in `research/<project>/`. They can depend
on the package, but the package must not import from research scripts, examples or tests.
General package examples live in `examples/`; tests live in `tests/`.
