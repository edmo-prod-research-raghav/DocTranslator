"""loguru configuration.

Configures structured logging so every pipeline log line can be bound
with a `job_id` context field (via loguru's `.bind()`), and writes to
both stdout and a rotating file. Called once from the app factory in
main.py at startup.
"""

import sys

from loguru import logger


def configure_logging() -> None:
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    logger.add("logs/docflow.log", rotation="10 MB", retention="7 days", level="DEBUG")
