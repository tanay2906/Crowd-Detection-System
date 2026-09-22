"""
CrowdVision Logging Utility.

Provides a consistent logging setup across the application.
"""

import logging
import sys
from typing import Optional


_LOG_FORMAT = "[%(asctime)s] %(levelname)-8s %(name)-20s │ %(message)s"
_DATE_FORMAT = "%H:%M:%S"

_configured = False


def setup_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[str] = None,
) -> logging.Logger:
    """Create (or retrieve) a named logger with console + optional file output.

    Parameters
    ----------
    name : str
        Logger name (typically the module's ``__name__``).
    level : str
        Logging level string, e.g. ``"DEBUG"``, ``"INFO"``.
    log_file : str | None
        If provided, also write logs to this file path.

    Returns
    -------
    logging.Logger
    """
    global _configured

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Only add handlers once (on the root crowdvision logger)
    if not _configured:
        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root = logging.getLogger("crowdvision")
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        root.addHandler(console_handler)

        # Optional file handler
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)

        _configured = True

    return logger
