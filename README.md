# PanODE-DPMM

[![CI](https://github.com/PeterPonyu/PanODE-DPMM/actions/workflows/ci.yml/badge.svg)](https://github.com/PeterPonyu/PanODE-DPMM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Research code for single-cell representation learning with DPMM-regularised autoencoders, ablation variants, external baselines, and figure tooling.

The page https://peterponyu.github.io/PanODE-DPMM/ explains the model with a drawing to try out, and shows how to install and run the code. It is plain HTML in `docs/`. The page has no results; they are in the preprint:

> Fu Z. *Adaptive Cluster-Count Autoencoders with Dirichlet Process Priors for Geometry-Aware Single-Cell Representation Learning*. bioRxiv preprint (2026). [doi:10.64898/2026.03.26.714611](https://doi.org/10.64898/2026.03.26.714611)

## Contents

- modular implementations of `Pure-AE`, `DPMM-Base`, `DPMM-Transformer`, `DPMM-Contrastive`, and `DPMM-FM`,
- reusable benchmarking and latent-space evaluation utilities under `benchmarks/` and `eval_lib/`,
- figure generation under `refined_figures/`,
- a local Next.js architecture viewer under `model-arch-viewer/`, and
- automated tests and CI.

## Repository layout

```text
PanODE-DPMM/
├── models/                Core PanODE-DPMM model implementations
├── eval_lib/              Portable evaluation and baseline library
├── benchmarks/            Internal benchmarking, validation, and figure helpers
├── experiments/           Experiment orchestration and result-merging utilities
├── refined_figures/       Figure generation pipeline
├── scripts/               Dataset prep and experiment refresh helpers
├── model-arch-viewer/     Local Next.js viewer for figure/layout preview
├── tests/                 Automated tests
├── utils/                 Shared utilities
└── vcd/                   Visual conflict detection helpers for figures
```

## Getting started

### Install the Python package

For the core Python workflow:

```bash
pip install -e ".[dev]"
```

For single-cell analysis extras:

```bash
pip install -e ".[dev,bio]"
```

For optional graph encoder support (PyTorch Geometric does not work with PyTorch 2.16 yet):

```bash
pip install -e ".[dev,graph]" "torch<2.16"
```

### Optional environment variables

You can either pass dataset paths explicitly to commands, or set these optional environment variables:

- `PANODE_DATASETS_ROOT` — base folder for local `.h5ad` datasets
- `PANODE_DEFAULT_DATASET` — default dataset file used by benchmark smoke tests
- `PANODE_FONT_DIR` — folder with your own Arial files. The figures use Arial if it is there or installed, otherwise Liberation Sans or DejaVu Sans; Arial is not a free font and is not part of this repository

### Common workflows

Run a smoke benchmark (needs the `bio` extra; `--override-epochs` sets the epochs for every model):

```bash
python -m benchmarks.runners.benchmark_base \
  --data-path /path/to/data.h5ad \
  --override-epochs 5 \
  --no-early-stopping \
  --series dpmm
```

Run the external benchmark pipeline:

```bash
python -m experiments.run_external_benchmark --datasets setty --epochs 100
python -m experiments.merge_external_results
```

Generate refined figures locally:

```bash
python -m refined_figures.generate_all
```

Run the automated tests:

```bash
pytest
```

Launch the local architecture viewer:

```bash
cd model-arch-viewer
npm install
npm run dev
```

## Development

```bash
pre-commit install   # enable local checks after installing dev deps
pytest               # run tests before opening a PR
```

## Citation

If this repository contributes to your work, please cite the preprint above; `CITATION.cff` has the details.
