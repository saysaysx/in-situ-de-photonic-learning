"""Live progress logging shared by all benchmark/ablation scripts.

Every message is printed immediately with ``flush=True`` and appended to
``results/progress.log`` so that long runs can be followed in real time.
"""
from __future__ import annotations

import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = ROOT / "results" / "progress.log"


class ProgressLogger:
    """Print to stdout with flush=True and mirror every line to a log file."""

    def __init__(self, log_path=None, reset: bool = False):
        self.log_path = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if reset:
            self.log_path.write_text("", encoding="utf-8")

    def __call__(self, msg: object = "") -> None:
        text = str(msg)
        print(text, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    def header(self, title: str) -> None:
        self("=" * 78)
        self(title)
        self("=" * 78)


def format_eta(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


class ProgressTracker:
    """Tracks configs/epochs and prints the standard progress line."""

    def __init__(self, total_configs: int, total_epochs_all: int,
                 logger: ProgressLogger, total_time_sec: float | None = None):
        self.total_configs = max(1, int(total_configs))
        self.total_epochs_all = max(1, int(total_epochs_all))
        self.log = logger
        self.done_epochs = 0
        self.t0 = time.perf_counter()
        self.total_time_sec = total_time_sec

    def start_config(self, cfg_idx: int, context: str, epochs: int) -> None:
        self.log(f"[конфиг {cfg_idx}/{self.total_configs}] старт: {context} | эпох={epochs}")

    def epoch_done(self, cfg_idx: int, epoch: int, total_epochs: int,
                   loss: float, acc: float, epoch_time: float,
                   context: str = "") -> float:
        self.done_epochs += 1
        elapsed = time.perf_counter() - self.t0
        remaining = max(0, self.total_epochs_all - self.done_epochs)
        # Account for both training and periodic evaluation time.
        avg_per_epoch = elapsed / max(1, self.done_epochs)
        if self.total_time_sec is not None:
            eta = max(0.0, self.total_time_sec - elapsed)
        else:
            eta = avg_per_epoch * remaining
        ctx = f" ({context})" if context else ""
        self.log(f"[конфиг {cfg_idx}/{self.total_configs} | эпоха {epoch}/{total_epochs}]{ctx} "
                 f"Loss={loss:.4f} Acc={acc:.2f}% Время эпохи={epoch_time:.2f}s "
                 f"ETA={format_eta(eta)}")
        return eta
