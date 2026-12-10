"""The Learn tab: ``citygate.academy.play`` is a blocking question-and-answer loop, so it runs in a thread.

``play`` calls ``show(text)`` to print and ``ask(prompt)`` to read one line. Here ``show`` writes to a log
and ``ask`` waits for the learner to submit the tab's input box.
"""

from __future__ import annotations

import queue
import threading
from datetime import date

from textual import work
from textual.app import ComposeResult
from textual.widgets import Button, Input, RichLog, TabPane

from citygate.academy.play import play
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse

POLL_SECONDS = 0.2  # how often a waiting ``ask`` checks that the tab still exists


class _SessionClosed(Exception):
    """The console closed while a session was waiting for an answer."""


class LearnPane(TabPane):
    def __init__(self, settings: Settings, **kwargs) -> None:
        super().__init__("Learn", **kwargs)
        self.settings = settings
        self._answers: queue.Queue[str] = queue.Queue()
        self._console_closed = threading.Event()

    def compose(self) -> ComposeResult:
        yield Button("Start today's session", id="learn-start")
        yield RichLog(id="learn-log", wrap=True, markup=False)
        yield Input(placeholder="Your answer, then Enter", id="learn-input", disabled=True)

    def on_unmount(self) -> None:
        self._console_closed.set()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "learn-start":
            event.button.disabled = True
            self.run_session()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "learn-input":
            return
        event.stop()
        self.query_one("#learn-log", RichLog).write(f"> {event.value}")
        event.input.value = ""
        event.input.disabled = True
        self._answers.put(event.value)

    @work(thread=True, exclusive=True)
    def run_session(self) -> None:
        try:
            with Warehouse(self.settings.warehouse_path, read_only=True) as warehouse:
                play(self.settings, warehouse, self._ask, self._show, date.today())
        except _SessionClosed:
            return
        self.app.call_from_thread(self._finish)

    def _show(self, text: str) -> None:
        self.app.call_from_thread(self.query_one("#learn-log", RichLog).write, text)

    def _ask(self, prompt: str) -> str:
        self.app.call_from_thread(self._open_input, prompt)
        while not self._console_closed.is_set():
            try:
                return self._answers.get(timeout=POLL_SECONDS)
            except queue.Empty:
                continue
        raise _SessionClosed

    def _open_input(self, prompt: str) -> None:
        box = self.query_one("#learn-input", Input)
        box.placeholder = prompt.strip()
        box.disabled = False
        box.focus()

    def _finish(self) -> None:
        self.query_one("#learn-start", Button).disabled = False
