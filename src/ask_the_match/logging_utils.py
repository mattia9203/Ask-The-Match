"""Logging configuration using Rich when available."""

from __future__ import annotations

import logging

from rich.logging import RichHandler


def configure_logging(verbose: bool = False) -> None:
    """Configure root logger for CLI execution."""
    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    handler = RichHandler(
        rich_tracebacks=True,
        show_path=verbose,
        markup=False,
    )
    handler.setLevel(level)
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[handler],
    )
    # Keep noisy HTTP libraries quiet unless verbose.
    if not verbose:
        for noisy in ("urllib3", "httpx", "httpcore", "huggingface_hub", "matplotlib"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
