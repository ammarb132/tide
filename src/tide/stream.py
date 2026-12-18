"""tide.stream — replayable transcript chunks and the read-only intent buffer.

Round 3 defines the seam between speech/typing input and the planner:

    TranscriptChunk  one timestamped text event (partial hypothesis or final)
    replay_chunks    deterministic (or paced) replay of a chunk stream
    StreamIntentBuffer
        partial (final=False) -> run plan_fn for a HYPOTHESIS only; never execute
        final   (final=True)  -> end-of-speech commit timestamp; partials counted
        a new final while an earlier utterance is in flight bumps the CancelEpoch
        so the scheduler cancels the old turn's remaining queued nodes (barge-in)

Pure stdlib: no audio capture, no ASR model, no I/O beyond a JSONL fixture file.
"""
from __future__ import annotations
import json
import time
from dataclasses import dataclass
from pathlib import Path
__all__ = ['TranscriptChunk', 'load_transcript_jsonl', 'replay_chunks', 'StreamIntentBuffer']

@dataclass(frozen=True)
class TranscriptChunk:
    t_ms: int
    text: str
    final: bool = True
    utterance_id: str = ''
    conf: float = 1.0

    def to_dict(self) -> dict:
        return {'t_ms': int(self.t_ms), 'text': self.text, 'final': bool(self.final), 'utterance_id': self.utterance_id, 'conf': float(self.conf)}

    @classmethod
    def from_dict(cls, d: dict) -> 'TranscriptChunk':
        if not isinstance(d, dict):
            raise ValueError('transcript chunk must be a JSON object')
        if 'text' not in d or not isinstance(d['text'], str):
            raise ValueError("transcript chunk requires a string 'text' field")
        return cls(t_ms=int(d.get('t_ms', 0)), text=d['text'], final=bool(d.get('final', True)), utterance_id=str(d.get('utterance_id', '') or ''), conf=float(d.get('conf', 1.0)))

def load_transcript_jsonl(path: str | Path) -> list[TranscriptChunk]:
    chunks: list[TranscriptChunk] = []
    with open(Path(path).expanduser(), 'r', encoding='utf-8') as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            try:
                obj = json.loads(line)
                chunks.append(TranscriptChunk.from_dict(obj))
            except (ValueError, TypeError) as e:
                raise ValueError(f'{path}:{lineno}: invalid transcript chunk: {e}') from e
    return sorted(chunks, key=lambda c: c.t_ms)

def replay_chunks(chunks, *, realtime: bool=False, speed: float=1.0):
    if speed <= 0:
        raise ValueError('speed must be > 0')
    prev: int | None = None
    for chunk in chunks:
        if realtime and prev is not None:
            delay = (int(chunk.t_ms) - prev) / float(speed) / 1000.0
            if delay > 0:
                time.sleep(delay)
        prev = int(chunk.t_ms)
        yield chunk

class StreamIntentBuffer:

    def __init__(self, *, clock=time.perf_counter):
        self._clock = clock
        self.last_hypothesis = None
        self.last_partial: dict | None = None
        self.in_flight: str | None = None
        self._partials: dict[str, int] = {}
        self._partial_text: dict[str, str] = {}

    def mark_in_flight(self, utterance_id: str) -> None:
        self.in_flight = utterance_id

    def mark_complete(self, utterance_id: str | None=None) -> None:
        if utterance_id is None or self.in_flight == utterance_id:
            self.in_flight = None

    def partials_seen(self, utterance_id: str | None=None) -> int:
        if utterance_id is not None:
            return self._partials.get(utterance_id, 0)
        return sum(self._partials.values())

    def feed(self, chunk: TranscriptChunk, state: dict, *, plan_fn, cancel_epoch=None) -> dict:
        uid = chunk.utterance_id or ''
        if not chunk.final:
            t0 = self._clock()
            hypothesis = None
            source = None
            error = None
            try:
                res = plan_fn(chunk.text, state)
                if isinstance(res, tuple) and len(res) == 2:
                    hypothesis, source = res
                else:
                    hypothesis = res
            except Exception as e:
                error = f'{type(e).__name__}: {e}'
            infer_ms = round((self._clock() - t0) * 1000.0, 3)
            result = {'kind': 'partial', 'utterance_id': uid, 'text': chunk.text, 'hypothesis_plan': hypothesis, 'source': source, 'infer_ms': infer_ms}
            if error is not None:
                result['error'] = error
            self._partials[uid] = self._partials.get(uid, 0) + 1
            self._partial_text[uid] = chunk.text
            self.last_hypothesis = hypothesis
            self.last_partial = result
            return result
        end_of_speech_t0 = self._clock()
        partials = self._partials.get(uid, 0)
        barge_in = False
        if cancel_epoch is not None and self.in_flight is not None and (self.in_flight != uid):
            cancel_epoch.bump()
            barge_in = True
        self.in_flight = None
        self._partials.clear()
        self._partial_text.clear()
        self.last_hypothesis = None
        self.last_partial = None
        out = {'kind': 'final', 'utterance_id': uid, 'text': chunk.text, 'end_of_speech_t0': end_of_speech_t0, 'partials_seen': partials}
        if barge_in:
            out['barge_in'] = True
        return out

    def interrupt(self, cancel_epoch=None) -> int:
        self.in_flight = None
        self._partials.clear()
        self._partial_text.clear()
        self.last_hypothesis = None
        self.last_partial = None
        if cancel_epoch is not None:
            return cancel_epoch.bump()
        return 0
