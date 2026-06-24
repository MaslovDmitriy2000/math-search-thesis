"""Единая настройка логирования через loguru.

Использование:
    from src.common.logging_setup import setup_logging
    setup_logging("debug")  # или "info"
    from loguru import logger
    logger.info("hello")
"""

from __future__ import annotations

import sys

from loguru import logger


def setup_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """Настроить loguru: цветной stderr + опциональный файл."""
    logger.remove()  # убрать дефолтный handler
    logger.add(
        sys.stderr,
        level=level.upper(),
        format=(
            "<green>{time:HH:mm:ss}</green> "
            "<level>{level: <8}</level> "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> "
            "<level>{message}</level>"
        ),
        colorize=True,
    )
    if log_file:
        logger.add(
            log_file,
            level=level.upper(),
            rotation="10 MB",
            retention=5,
            compression="zip",
        )
