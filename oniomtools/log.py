import os
import sys

from loguru import logger

os.environ["JUPYTER_PLATFORM_DIRS"] = "1"


def log_setup(level="DEBUG"):
    logger.remove()
    logger.add(
        sys.stderr,
        colorize=True,
        format="<green>{time:YYYY-MM-DD at HH:mm:ss}</green>-{level}: {message}",
        level=level,
    )


def add_report_sink() -> int:
    """Route SUCCESS-level records to stdout as bare messages.

    Used for always-shown report output (replacing print()), so it keeps the
    plain stdout layout and stays redirectable. sys.stdout is looked up per
    message, so a later swap (e.g. pytest capture) is honored. Returns the
    handler id.
    """
    return logger.add(
        lambda message: sys.stdout.write(message),
        format="{message}",
        level="SUCCESS",
        filter=lambda record: record["level"].name == "SUCCESS",
    )
