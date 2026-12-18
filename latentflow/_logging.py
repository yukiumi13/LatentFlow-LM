"""Rank-aware standard-library logging configuration for CLI entrypoints.

Library modules should only call ``logging.getLogger(__name__)`` and never
configure handlers on import. CLI entrypoints call :func:`configure_logging`
once at startup.
"""

from __future__ import annotations

import logging
import os
import sys

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_RANK_FORMAT = "%(asctime)s | %(levelname)-7s | r%(rank)d | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_rank() -> int:
    """Return the current distributed process rank (0 when single-process)."""
    for var in ("RANK", "LOCAL_RANK"):
        val = os.environ.get(var)
        if val is not None:
            try:
                return int(val)
            except ValueError:
                pass
    return 0


class _RankFilter(logging.Filter):
    """Attach ``record.rank`` and optionally suppress non-zero ranks."""

    def __init__(self, rank: int, *, log_all_ranks: bool) -> None:
        super().__init__()
        self._rank = rank
        self._log_all_ranks = log_all_ranks

    def filter(self, record: logging.LogRecord) -> bool:
        record.rank = self._rank
        if self._log_all_ranks or self._rank == 0:
            return True
        return record.levelno >= logging.WARNING


def configure_logging(
    level: int | str = logging.INFO,
    *,
    log_all_ranks: bool = False,
    log_file: str | os.PathLike[str] | None = None,
) -> None:
    """Configure root logging for a ``latentflow`` CLI process.

    Args:
        level: Logging level (e.g. ``logging.INFO`` or ``"DEBUG"``).
        log_all_ranks: If False, non-zero ranks emit only WARNING and above.
        log_file: Optional path to also write logs on rank 0 (or all ranks
            when ``log_all_ranks=True``).
    """
    rank = get_rank()
    fmt = _RANK_FORMAT if log_all_ranks else _DEFAULT_FORMAT
    formatter = logging.Formatter(fmt=fmt, datefmt=_DATE_FORMAT)
    rank_filter = _RankFilter(rank, log_all_ranks=log_all_ranks)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(rank_filter)
    root.addHandler(stream_handler)

    if log_file is not None and (rank == 0 or log_all_ranks):
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(rank_filter)
        root.addHandler(file_handler)
