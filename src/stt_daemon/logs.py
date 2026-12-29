"""Log output: one JSON object per line (OTel field names) to the journal, else text on stderr."""

import json
import logging
import os
import sys
import time
import traceback
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from . import __version__

type Attribute = str | int | float | bool

SERVICE = "stt-daemon"
TEXT_FORMAT = "%(levelname)s %(name)s: %(message)s"
_SEVERITIES = {
    logging.DEBUG: (5, "DEBUG"),
    logging.INFO: (9, "INFO"),
    logging.WARNING: (13, "WARN"),
    logging.ERROR: (17, "ERROR"),
    logging.CRITICAL: (21, "FATAL"),
}


def event(name: str, attributes: Mapping[str, Attribute]) -> dict[str, Any]:
    """`extra` for a log call that records an event."""
    return {"event_name": name, "attributes": attributes}


def setup(level: str) -> None:
    if _stdout_is_journal():
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
    else:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(TEXT_FORMAT))
    logging.basicConfig(level=level, handlers=[handler])


def _stdout_is_journal() -> bool:
    stream = os.environ.get("JOURNAL_STREAM")
    if not stream:
        return False
    try:
        stat = os.fstat(sys.stdout.fileno())
    except (OSError, ValueError):
        return False
    return stream == f"{stat.st_dev}:{stat.st_ino}"


class JsonFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__()
        self._process = {
            "service.name": SERVICE,
            "service.version": __version__,
            "service.instance.id": _ulid(),
            "process.pid": os.getpid(),
        }

    def format(self, record: logging.LogRecord) -> str:
        number, text = _SEVERITIES[max(logging.DEBUG, min(record.levelno // 10 * 10, 50))]
        at = datetime.fromtimestamp(record.created, UTC).isoformat(timespec="microseconds")
        line: dict[str, Any] = {
            "timestamp": at.replace("+00:00", "Z"),
            "severity_number": number,
            "severity_text": text,
        }
        if (name := getattr(record, "event_name", None)) is not None:
            line["event_name"] = name
        line |= {"body": record.getMessage(), **self._process, "logger.name": record.name}
        line |= getattr(record, "attributes", {})
        if record.exc_info and (error := record.exc_info[1]) is not None:
            line |= {
                "exception.type": type(error).__qualname__,
                "exception.message": str(error),
                "exception.stacktrace": "".join(traceback.format_exception(error)),
            }
        return json.dumps(line, ensure_ascii=False, separators=(",", ":"))


def _ulid() -> str:
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    value = (time.time_ns() // 1_000_000 << 80) | int.from_bytes(os.urandom(10))
    return "".join(alphabet[value >> shift & 31] for shift in range(125, -1, -5))
