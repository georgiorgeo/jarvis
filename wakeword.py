"""Acoustic wake word gating via openWakeWord.

The transcript wake word in jarvis.py matches *after* Whisper has run, so
every sentence spoken anywhere near the machine gets transcribed and then
thrown away. That burns CPU on private conversation and is why WAKE_ALIASES
has to list ten spellings of "jarvis" - Whisper never hears the name twice
the same way.

This gates on the audio itself. Whisper only ever sees speech that followed
the wake phrase, so the mishearing problem disappears along with the wasted
transcription.

openWakeWord ships a pretrained `hey_jarvis` model, which is why the phrase
is "hey jarvis" rather than a bare "jarvis" - a single short word gives the
detector too little to work with and fires constantly.
"""

from __future__ import annotations

# openWakeWord's melspectrogram frontend is fixed at 80ms of 16kHz audio.
CHUNK_SAMPLES = 1280
CHUNK_RATE = 16000

# Bundled models, by the name openWakeWord knows them as.
PRETRAINED = ("hey_jarvis", "alexa", "hey_mycroft", "hey_rhasspy",
              "timer", "weather")


class WakeWord:
    """Streaming detector. Feed it audio blocks, ask if the phrase landed.

    Scores are per-frame probabilities. A single frame over the threshold is
    enough - openWakeWord already smooths internally, and requiring a run of
    hot frames just adds latency to the one interaction the user is waiting
    on.
    """

    def __init__(self, model: str = "hey_jarvis", threshold: float = 0.5,
                 framework: str = "onnx") -> None:
        import numpy as np

        from openwakeword.model import Model

        self._np = np
        self.model_name = model
        self.threshold = threshold
        try:
            self.model = Model(wakeword_models=[model],
                               inference_framework=framework)
        except Exception as exc:                       # noqa: BLE001
            raise RuntimeError(
                f"could not load wake word model '{model}': {exc}. "
                f"Run `python -c \"import openwakeword.utils as u; "
                f"u.download_models()\"` to fetch the pretrained set, or pass "
                f"a path to your own .onnx.") from exc
        # openWakeWord keys its scores by the model's own label, which for a
        # custom .onnx is the filename rather than what we asked for.
        self.key = next(iter(self.model.models))
        self._tail = np.empty(0, dtype=np.int16)
        self.last_score = 0.0

    def reset(self) -> None:
        """Clear detector state. Call after a trigger, and after speaking.

        Without this the frames that just fired stay inside the model's
        buffer and immediately re-fire on the next call.
        """
        self._tail = self._np.empty(0, dtype=self._np.int16)
        self.last_score = 0.0
        try:
            self.model.reset()
        except Exception:                              # noqa: BLE001
            pass

    def feed(self, block) -> float:
        """Push one float32 block. Returns the highest score seen in it.

        The mic hands us 30ms blocks (480 samples) but the model wants 80ms
        (1280), so whatever doesn't divide evenly is carried into the next
        call rather than dropped - dropping it would punch holes in the
        phrase and cost detections.
        """
        np = self._np

        pcm = np.clip(np.asarray(block, dtype="float32").reshape(-1), -1.0, 1.0)
        pcm = (pcm * 32767).astype(np.int16)
        buf = np.concatenate((self._tail, pcm)) if self._tail.size else pcm

        best = 0.0
        offset = 0
        while buf.size - offset >= CHUNK_SAMPLES:
            chunk = buf[offset:offset + CHUNK_SAMPLES]
            offset += CHUNK_SAMPLES
            scores = self.model.predict(chunk)
            best = max(best, float(scores.get(self.key, 0.0)))
        self._tail = buf[offset:]
        self.last_score = best
        return best

    def triggered(self, block) -> bool:
        return self.feed(block) >= self.threshold


def build_wake_word(args):
    """Return a WakeWord, or None when acoustic gating is switched off."""
    if getattr(args, "wake_model", "none") in ("none", "", None):
        return None
    return WakeWord(model=args.wake_model, threshold=args.wake_threshold)
