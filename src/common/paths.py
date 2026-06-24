"""Пути к данным, моделям, кешам.

Большие артефакты (датасеты, модели, кеши) хранятся вне директории проекта.
Конкретные пути читаются из переменных окружения с разумными значениями
по умолчанию.
"""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Корень репозитория (директория с pyproject.toml)."""
    here = Path(__file__).resolve()
    # src/common/paths.py -> src/common -> src -> repo root
    return here.parent.parent.parent


def _env_path(var: str, default: Path) -> Path:
    """Читать путь из env, fallback к default. Создать если не существует."""
    val = os.environ.get(var)
    p = Path(val) if val else default
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir() -> Path:
    """Корневая директория датасетов."""
    return _env_path("MATHIR_DATA", Path.home() / "math-search-data" / "datasets")


def models_dir() -> Path:
    """Локальные веса моделей (если что-то качаем напрямую вне HF cache)."""
    return _env_path("MATHIR_MODELS", Path.home() / "math-search-data" / "models")


def hf_cache_dir() -> Path:
    """HuggingFace cache (HF_HOME / TRANSFORMERS_CACHE)."""
    return _env_path("HF_HOME", Path.home() / "math-search-data" / "cache" / "huggingface")


def ensure_hf_cache_env() -> None:
    """Принудительно выставить HF_HOME / TRANSFORMERS_CACHE на наш путь.

    Держит кеши HuggingFace вне директории проекта.
    """
    cache = str(hf_cache_dir())
    os.environ.setdefault("HF_HOME", cache)
    os.environ.setdefault("TRANSFORMERS_CACHE", cache)
    os.environ.setdefault("HF_DATASETS_CACHE", cache)
