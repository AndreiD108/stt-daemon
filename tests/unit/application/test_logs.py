import json
import logging
import os
import re
import sys
from pathlib import Path

import pytest

from stt_daemon import logs


def _record(level: int = logging.INFO, **fields: object) -> logging.LogRecord:
    record = logging.LogRecord("stt_daemon.x", level, __file__, 1, "took %d ms", (5,), None)
    vars(record).update(fields)
    return record


def test_an_event_is_one_json_line_with_its_attributes() -> None:
    formatter = logs.JsonFormatter()
    extra = logs.event("commit.answered", {"commit.reason": "pause", "duration_ms": 5})
    text = formatter.format(_record(**extra))
    assert "\n" not in text
    line = json.loads(text)
    assert next(iter(line)) == "timestamp"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z", line["timestamp"])
    assert re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", line["service.instance.id"])
    assert (line["severity_number"], line["severity_text"]) == (9, "INFO")
    assert (line["event_name"], line["body"]) == ("commit.answered", "took 5 ms")
    assert (line["commit.reason"], line["duration_ms"]) == ("pause", 5)
    other = json.loads(formatter.format(_record()))
    assert "event_name" not in other
    assert other["service.instance.id"] == line["service.instance.id"]


def test_an_exception_becomes_attributes_of_its_line() -> None:
    try:
        raise ValueError("bad\nvalue")
    except ValueError:
        text = logs.JsonFormatter().format(_record(logging.ERROR, exc_info=sys.exc_info()))
    assert "\n" not in text
    line = json.loads(text)
    assert (line["severity_number"], line["severity_text"]) == (17, "ERROR")
    assert (line["exception.type"], line["exception.message"]) == ("ValueError", "bad\nvalue")
    assert "Traceback" in line["exception.stacktrace"]


@pytest.mark.parametrize("journal", [True, False])
def test_json_goes_out_only_when_stdout_is_the_journal(
    journal: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", root.level)
    with (tmp_path / "out").open("w") as out:
        stat = os.fstat(out.fileno())
        inode = stat.st_ino if journal else stat.st_ino + 1
        monkeypatch.setenv("JOURNAL_STREAM", f"{stat.st_dev}:{inode}")
        monkeypatch.setattr(sys, "stdout", out)
        logs.setup("INFO")
        formatter = root.handlers[0].formatter
    assert isinstance(formatter, logs.JsonFormatter) == journal
