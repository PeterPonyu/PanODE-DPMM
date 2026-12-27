"""The figure command of the README must at least start."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "benchmarks.figure_generators.common",
        "refined_figures.generate_all",
    ],
)
def test_figure_modules_import(module):
    importlib.import_module(module)
