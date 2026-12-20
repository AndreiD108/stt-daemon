"""A `transcribe` session on a file backend: the bytes are kept as sent and uploaded at stop.

It answers the slot and the server like a `Session`, but has no capture, VAD or link: no
`partial` or `progress` events, one upload, then the segments and the end.
"""

import asyncio
import logging
import struct
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from typing import IO, Any, Literal

from ..audio.frames import Attachment, epoch_ms
from ..backends.base import SAMPLE_RATE, FileAudio, FileBackend, OpenFailed, file_io
from ..config import data_dir
from .events import (
    EndReason,
    PreemptedBy,
    SessionEnded,
    SessionError,
    SessionEvent,
    SessionKind,
    SessionStarted,
)
from .options import MarkerRefused, SessionOptions
from .segments import Segments
from .session import State
from .timeline import Timeline

log = logging.getLogger(__name__)

WAV_HEADER_BYTES = 44
# The RIFF size field counts everything except the first eight bytes.
WAV_MAX_BYTES = (1 << 32) - 1 + 8


def _spool() -> IO[bytes]:
    # The system temp directory can be a RAM disk.
    directory = data_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return tempfile.TemporaryFile(dir=directory)


def wav_header(data_bytes: int, rate: int, channels: int) -> bytes:
    """A 44-byte RIFF header for s16le PCM."""
    block = 2 * channels
    return (
        struct.pack("<4sI4s", b"RIFF", 36 + data_bytes, b"WAVE")
        + struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, channels, rate, rate * block, block, 16)
        + struct.pack("<4sI", b"data", data_bytes)
    )


class UploadSession:
    def __init__(
        self,
        *,
        backend: FileBackend,
        options: SessionOptions,
        pcm: tuple[int, int] | None,
        emit: Callable[[SessionEvent], None],
        drain: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """`drain` waits until the client has read the events so far; the answer to a long
        file comes all at once, so the segments go out one by one."""
        self.session_id = uuid.uuid4().hex
        self.kind: SessionKind = "transcribe"
        self.started: SessionStarted | None = None
        self.audio_end = 0.0
        self.make_room: Callable[[], Coroutine[Any, Any, bool]] | None = None
        self._backend = backend
        self._options = options
        self._pcm_16k = pcm == (16000, 1)
        self._wav = None if self._pcm_16k else pcm
        self._limit = backend.max_file_bytes
        if self._wav is not None:
            self._limit = min(self._limit, WAV_MAX_BYTES) - WAV_HEADER_BYTES
        self._emit = emit
        self._drain = drain
        self._state: State = "new"
        self._file: IO[bytes] | None = None
        self._writing = asyncio.Lock()
        self._size = 0
        self._segments = Segments(
            auto_language=options.open.language == "auto",
            word_timestamps=options.word_timestamps,
        )
        self._ending_task: asyncio.Task[None] | None = None
        self._finishing = False
        self._ended: asyncio.Future[SessionEnded] = asyncio.get_running_loop().create_future()

    @property
    def state(self) -> State:
        return self._state

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def suspendable(self) -> bool:
        return False

    @property
    def suspended(self) -> bool:
        return False

    async def start(
        self, *, since: float | None = None, attachment: Attachment | None = None
    ) -> SessionStarted:
        if self._state != "new":
            raise RuntimeError("a session starts once")
        origin = time.monotonic()
        self.audio_end = origin
        self._segments.timeline = Timeline(origin, SAMPLE_RATE)
        self.started = SessionStarted(
            self.session_id,
            self._backend.name,
            self._options.open.language,
            epoch_ms(origin),
            self._options.open.previous_text,
            self.kind,
        )
        self._state = "running"
        self._emit(self.started)
        return self.started

    async def write(self, data: bytes) -> None:
        async with self._writing:
            if self._state != "running":
                return
            if self._size + len(data) > self._limit:
                self._fail(
                    "invalid_request",
                    f"{self._backend.name} accepts at most {self._limit} bytes in this format",
                )
                return
            try:
                await file_io(lambda: self._append(data))
            except OSError as exc:
                self._fail("internal", f"could not store the upload: {exc}")
                return
            self._size += len(data)

    def _append(self, data: bytes) -> None:
        if self._file is None:
            self._file = _spool()
            if self._wav is not None:
                self._file.seek(WAV_HEADER_BYTES)
        self._file.write(data)

    def add_marker(
        self, marker: str, at: int | None = None, *, arrived: float | None = None
    ) -> int:
        """`at` is `started_at` plus audio ms, and required: the audio's length is known only
        once the backend answers."""
        if self._state != "running" or self.started is None:
            if self._state == "new":
                raise MarkerRefused("no_session", "the session hasn't started; wait for it")
            raise MarkerRefused(
                "session_stopping", "the session is ending and takes no more markers"
            )
        if at is None:
            raise MarkerRefused(
                "invalid",
                f"{self._backend.name} reads the audio only at stop, so a marker needs at "
                "(started_at plus the audio ms)",
            )
        at_ms = at - self.started.started_at
        if at_ms < 0:
            raise MarkerRefused(
                "out_of_range", "the marker's time is before the session's first audio"
            )
        self._segments.markers.add(marker, at_ms)
        return at_ms

    async def stop(self, reason: Literal["stopped", "evicted"] = "stopped") -> SessionEnded:
        """Upload what came, wait for the answer however long it takes, end."""
        if self._state == "running":
            self._state = "stopping"
            self._ending_task = asyncio.create_task(self._upload(reason))
        return await self.wait_ended()

    async def cancel(
        self, reason: Literal["cancelled", "client_gone"] = "cancelled"
    ) -> SessionEnded:
        """Drop the input; an upload in flight is cut off and its answer never comes."""
        if self._state == "running":
            # Disconnect can arrive while the command worker is writing to disk.
            async with self._writing:
                if self._state == "running":
                    self._state = "ending"
                    self._segments.markers.clear()
                    self._finish(reason)
        elif self._state == "stopping" and not self._finishing:
            assert self._ending_task is not None
            self._state = "ending"
            self._segments.markers.clear()
            self._ending_task.cancel()
            await asyncio.wait([self._ending_task])
            if not self._finishing:
                self._finish(reason)
        return await self.wait_ended()

    async def wait_ended(self) -> SessionEnded:
        if self._state == "new":
            raise RuntimeError("the session hasn't started")
        return await asyncio.shield(self._ended)

    async def suspend(self, by: PreemptedBy) -> bool:
        return False

    async def resume(self) -> bool:
        return False

    def give_up(self, code: str, message: str) -> None:
        self._fail(code, message)

    def _fail(self, code: str, message: str) -> None:
        if self._state == "running":
            self._state = "ending"
            self._finish("error", SessionError(code, message, fatal=True))

    def _prepare(self) -> FileAudio:
        assert self._file is not None
        self._file.seek(0)
        if self._wav is not None:
            self._file.write(wav_header(self._size, *self._wav))
            self._file.seek(0)
        return FileAudio(self._file, self._pcm_16k)

    async def _upload(self, reason: Literal["stopped", "evicted"]) -> None:
        if not self._size:
            self._finish(
                "error", SessionError("invalid_request", "no audio came before stop", True)
            )
            return
        try:
            audio = await file_io(self._prepare)
            answers = await self._backend.transcribe_file(audio, self._options.open)
        except OpenFailed as exc:
            self._finish("error", SessionError(exc.code, exc.message, fatal=True))
            return
        except Exception as exc:
            log.exception("session %s: upload failed", self.session_id)
            message = f"the daemon failed while uploading: {exc}"
            self._finish("error", SessionError("internal", message, fatal=True))
            return
        assert self.started is not None
        origin = self._segments.timeline.origin
        length_s = max((a.audio_end_s for a in answers), default=0.0)
        self._segments.timeline.sent(0, origin, round(length_s * SAMPLE_RATE), cut=False)
        self.audio_end = origin + length_s
        for i, answer in enumerate(answers):
            if (segment := self._segments.committed(answer, i == len(answers) - 1)) is not None:
                self._emit(segment)
                if self._drain is not None:
                    await self._drain()
        self._finish(reason)

    def _finish(self, reason: EndReason, error: SessionError | None = None) -> None:
        self._finishing = True
        self._state = "ending"
        self._ending_task = asyncio.create_task(self._close_and_end(reason, error))

    async def _close_and_end(self, reason: EndReason, error: SessionError | None) -> None:
        if self._file is not None:
            try:
                await asyncio.to_thread(self._file.close)
            except OSError:
                log.exception("session %s: closing upload file failed", self.session_id)
        if (segment := self._segments.leftover(self.audio_end)) is not None:
            self._emit(segment)
        if error is not None:
            self._emit(error)
        transcript = self._segments.transcript
        ended = SessionEnded(
            reason,
            transcript.final_text,
            self._segments.timeline.to_ms(self.audio_end),
            len(transcript.segments),
            plain_text=transcript.plain_text,
        )
        self._state = "ended"
        self._ended.set_result(ended)
        self._emit(ended)
