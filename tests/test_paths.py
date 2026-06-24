"""Sanity-тесты для модуля src.common.paths."""

from __future__ import annotations

from pathlib import Path

from src.common.paths import (
    data_dir,
    hf_cache_dir,
    models_dir,
    project_root,
)


def test_project_root_has_pyproject():
    root = project_root()
    assert (root / "pyproject.toml").exists()


def test_data_dir_creates():
    p = data_dir()
    assert p.exists()
    assert p.is_dir()


def test_models_dir_creates():
    p = models_dir()
    assert p.exists()
    assert p.is_dir()


def test_hf_cache_dir_creates():
    p = hf_cache_dir()
    assert p.exists()
    assert p.is_dir()


