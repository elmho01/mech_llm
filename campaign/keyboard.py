"""What you type in the terminal: answers to the questions, and "stop" (or "q") at any time."""
import queue
import sys
import threading

from core import runlog

STOP_WORDS = ("stop", "q")


class Keyboard:
    """The one reader of the terminal. `stop` is an Event that is set for good once stop was typed: the running round
    ends at once, and every later question is answered "q"."""

    def __init__(self):
        self.stop = threading.Event()
        self.lines = queue.Queue()
        self.closed = False                  # the terminal's input is closed
        self.reading = False

    def start(self):
        """Begin to read. Not before the request itself was typed: that is read with input()."""
        if not self.reading:
            self.reading = True
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in sys.stdin:
                line = line.strip()
                runlog.write("typed", text=line)
                if line.lower() in STOP_WORDS:
                    self.stop.set()
                self.lines.put(line)
        except (OSError, ValueError):
            pass
        self.closed = True

    def forget_typed(self):
        """Drop the lines typed before a question was asked, so they cannot answer it."""
        dropped = []
        while not self.lines.empty():
            dropped.append(self.lines.get())
        if any(dropped):
            runlog.write("typed_before_question", lines=dropped)

    def ask(self, question):
        """The next line typed. Raises EOFError when the input is closed. After stop the answer is always "q"."""
        self.start()
        if self.stop.is_set():
            print(question + "q (stopped)", flush=True)
            runlog.write("answer", question=question.strip(), answer="q", by="code: stopped earlier")
            return "q"
        print(question, end="", flush=True)
        runlog.write("question", question=question.strip())
        while True:
            try:
                answer = self.lines.get(timeout=0.5)
            except queue.Empty:
                if self.closed:
                    runlog.write("answer", question=question.strip(), answer=None, by="nobody: input closed")
                    raise EOFError
                continue
            runlog.write("answer", question=question.strip(), answer=answer, by="user")
            return answer

    def ask_or(self, question, default):
        """ask(), or `default` when the input is closed."""
        self.forget_typed()
        try:
            return self.ask(question)
        except EOFError:
            return default
