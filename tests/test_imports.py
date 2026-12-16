"""Every module of the package imports (catches stale module paths after refactors)."""

import importlib
import pkgutil

import pytest

import grv_sam3

MODULES = sorted(m.name for m in pkgutil.walk_packages(grv_sam3.__path__, "grv_sam3."))


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)
