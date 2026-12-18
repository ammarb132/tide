"""Six-clock timeline for a Tide action: observation → transport → inference →
dispatch → response → feedback.

Every latency claim must come from a Clock.  A Clock records monotonic marks
(perf_counter) with optional fields and emits JSONL; `summary()` gives the
elapsed between marks.  Never use wall-clock time for latency (NTP can jump).
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

PHASES = ("observation", "transport", "inference", "dispatch", "response", "feedback")


class Clock:
    """Record named marks on one monotonic timeline. Thread-safe."""

    def __init__(self, *, t0: float | None = None, label: str = ""):
        self.t0 = time.perf_counter() if t0 is None else t0
        self.label = label
        self._events: list[dict] = []
        self._lock = threading.Lock()

    # -- marks ---------------------------------------------------------------
    def now_ms(self) -> float:
        return round((time.perf_counter() - self.t0) * 1000.0, 3)

    def mark(self, name: str, **fields) -> float:
        t = self.now_ms()
        ev = {"t_ms": t, "name": name}
        ev.update(fields)
        with self._lock:
            self._events.append(ev)
        return t

    @contextmanager
    def phase(self, name: str, **fields):
        """`with clock.phase("inference"): ...` adds start and end marks."""
        self.mark(name + ".start", **fields)
        try:
            yield
        finally:
            self.mark(name + ".end", **fields)

    # -- read ----------------------------------------------------------------
    @property
    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    def elapsed(self, start: str, end: str | None = None) -> float | None:
        """ms between the first mark named `start` and the next mark named `end` (or last)."""
        ev = self.events
        i = next((k for k, e in enumerate(ev) if e["name"] == start), None)
        if i is None:
            return None
        if end is None:
            return round(ev[-1]["t_ms"] - ev[i]["t_ms"], 3)
        j = next((k for k in range(i + 1, len(ev)) if ev[k]["name"] == end), None)
        if j is None:
            return None
        return round(ev[j]["t_ms"] - ev[i]["t_ms"], 3)

    def summary(self) -> dict:
        ev = self.events
        if not ev:
            return {"label": self.label, "marks": 0, "total_ms": 0.0, "phases_ms": {}}
        phases: dict[str, float] = {}
        for p in PHASES:
            s = next((e for e in ev if e["name"] == p + ".start"), None)
            t = next((e for e in ev if e["name"] == p + ".end"), None)
            if s is not None and t is not None:
                phases[p] = round(t["t_ms"] - s["t_ms"], 3)
        return {
            "label": self.label,
            "marks": len(ev),
            "total_ms": ev[-1]["t_ms"],
            "phases_ms": phases,
        }

    def to_jsonl(self, path: str | Path, *, append: bool = True) -> None:
        mode = "a" if append else "w"
        with open(path, mode) as f:
            for e in self.events:
                f.write(json.dumps(e, sort_keys=True) + "\n")

    def to_record(self) -> dict:
        return {"label": self.label, "events": self.events, "summary": self.summary()}
