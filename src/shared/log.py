"""Progress logging: timestamped lines to a log file and stdout, and an ETA formatter."""
import time


class Log:
    """Progress logger: writes timestamped lines to a log file (mirrored locally) and stdout."""

    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


def fmt_eta(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m{sec % 60:02d}s"
