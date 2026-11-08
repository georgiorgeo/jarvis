#!/usr/bin/env python3
"""jarvis client - mic in, spoken answer out. macOS and Windows.

    python jarvis.py --stt-only                    # phase 0, audio chain only
    python jarvis.py --brain local                 # standalone, no hub
    python jarvis.py --hub http://your-server:8765   # shared brain

With a hub, this machine also registers its safe actions, so the assistant on
your other machine can ask it for status, speak on it, lock it and so on.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import wave
from urllib.parse import quote

import protocol
from capabilities import Capabilities, current_platform
from voice import build_voice

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_MS = 30
FRAMES_PER_BLOCK = SAMPLE_RATE * BLOCK_MS // 1000

VOICE_SYSTEM_PROMPT = (
    "You are a spoken voice assistant. Your replies are read aloud by a "
    "text-to-speech engine, so: no markdown, no bullet points, no code blocks, "
    "no emoji, no URLs unless asked. Write plain sentences a person would say. "
    "Be brief - two to four sentences unless the user explicitly asks for a "
    "long report. If you do not know something, say so in one sentence."
)

RESET_PHRASES = {"new chat", "reset", "forget that", "start over"}

# Whisper transcribing Greek does not make the model answer in Greek - it
# will happily read a Greek question and reply in English. It has to be told.
LANGUAGE_NAMES = {"el": "Greek", "en": "English"}


def language_hint(language: str) -> str:
    if language == "auto":
        return (" The user may switch language between turns. Always reply in "
                "the same language they just used, and never mix two "
                "languages in one reply.")
    name = LANGUAGE_NAMES.get(language)
    if not name or language == "en":
        return ""
    return (f" The user speaks {name}. Reply only in {name}, in plain "
            f"{name} script.")


def system_prompt_for(language: str) -> str:
    return VOICE_SYSTEM_PROMPT + language_hint(language)

# Whisper rarely spells an invented name the same way twice, so a configured
# wake word is matched against its usual mishearings too.
WAKE_ALIASES = {
    "zarvis": ("zarvis", "jarvis", "sarvis", "zervis", "jervis", "javis",
               "zarvus", "charvis", "starvis", "harvis"),
    "jarvis": ("jarvis", "zarvis", "javis", "jervis", "harvis", "sarvis",
               "charvis", "starvis", "jarvus", "arvis", "arvish", "jarvish",
               "garvis", "marvis", "travis"),
    # Whisper writes Greek in Greek script, so the Latin spellings above can
    # never match a Greek transcript - the name comes back transliterated.
    "τζάρβις": ("τζάρβις", "τζαρβις", "τζάρβι", "τζέρβις", "γιάρβις",
                "γιαρβις", "τσάρβις", "ζάρβις", "τζάρβης", "jarvis"),
}
# "hey jarvis" often lands as "hey it's arvish" - Whisper inserts a filler
# word rather than admitting it heard a name it does not know.
WAKE_PREFIXES = ("hey", "hi", "ok", "okay", "yo", "it's", "its",
                 # Greek equivalents of "hey"/"ok"
                 "ε", "έ", "γεια", "έι", "ει", "οκ", "εντάξει", "ρε", "σου")

# Sensible wake word when no --wake-word is given, per language.
WAKE_WORD_BY_LANGUAGE = {"el": "τζάρβις"}


def wake_variants(word: str) -> tuple[str, ...]:
    """Every spelling that counts as the wake word. Empty tuple disables it."""
    word = (word or "").strip().lower()
    if not word:
        return ()
    return WAKE_ALIASES.get(word, (word,))


def normalize_word(word: str) -> str:
    """Lowercase, strip punctuation and drop accents.

    Greek is written with diacritics that Whisper places inconsistently -
    Ετζάρβεις, ετζαρβις, Έτζαρβεις are all the same utterance to a listener
    and must be the same string to us.
    """
    stripped = unicodedata.normalize("NFD", word)
    stripped = "".join(c for c in stripped if not unicodedata.combining(c))
    return stripped.lower().strip(".,!?;:-\"'·»«…()")


def sounds_like_wake(word: str, variants, ratio: float = 0.75) -> bool:
    """Is this word the wake word, allowing for how badly it was heard?

    Exact alias lists work for English, where the name is at least a word
    Whisper knows. In Greek it comes back merged into the filler in front of
    it ("Ε τζάρβις" -> "Ετζάρβεις") and respelled every single time, so an
    alias list can never be complete. Similarity is the only thing that
    generalises.
    """
    heard = normalize_word(word)
    if not heard:
        return False
    for variant in variants:
        known = normalize_word(variant)
        if not known:
            continue
        if heard == known:
            return True
        # "Ετζάρβεις" - the filler got glued onto the front of the name.
        if len(known) >= 4 and known in heard:
            return True
        if difflib.SequenceMatcher(None, heard, known).ratio() >= ratio:
            return True
    return False


def strip_wake_word(text: str, variants) -> str | None:
    """Return what was said after the wake word, or None if it was absent.

    Only the start of the utterance counts, with an optional "hey"/"ok" in
    front. An empty string back means the wake word was all that was said.
    """
    raw = text.split()
    words = [normalize_word(w) for w in raw]
    if not words:
        return None
    # Skip up to two fillers, not one: "hey jarvis" comes back as
    # "Hey, it's Arvish" often enough that a single-word skip misses it.
    # Bounded at two so a long sentence of small words cannot walk the
    # index into the middle of the command.
    idx = 0
    prefixes = {normalize_word(p) for p in WAKE_PREFIXES}
    while idx < min(2, len(words) - 1) and words[idx] in prefixes:
        idx += 1
    if not sounds_like_wake(words[idx], variants):
        return None
    return " ".join(raw[idx + 1:]).lstrip(".,!?;:- ").strip()


# --------------------------------------------------------------------------
# microphone
# --------------------------------------------------------------------------
class Microphone:
    """Records speech segments, ending them on trailing silence."""

    def __init__(self, device=None, silence_ms: int = 700,
                 max_seconds: float = 30.0, threshold_mult: float = 4.0,
                 min_speech_ms: int = 250, no_speech_ms: int = 2500,
                 min_level: float = 0.01, max_level: float = 0.04) -> None:
        import numpy as np  # noqa: F401  (fail early with a clear message)
        import sounddevice as sd

        self._sd = sd
        self.device = device
        self.silence_blocks = max(1, silence_ms // BLOCK_MS)
        self.max_blocks = int(max_seconds * 1000 // BLOCK_MS)
        self.min_speech_blocks = max(1, min_speech_ms // BLOCK_MS)
        self.no_speech_blocks = max(1, no_speech_ms // BLOCK_MS)
        self.threshold_mult = threshold_mult
        self.min_level = min_level
        self.max_level = max_level
        self.noise_floor = 0.0
        self.threshold = min_level
        self._q: queue.Queue = queue.Queue()
        self._stream = None
        self._paused = threading.Event()

    def __enter__(self) -> "Microphone":
        self._stream = self._sd.InputStream(
            samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32",
            blocksize=FRAMES_PER_BLOCK, device=self.device,
            callback=self._callback)
        self._stream.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"  [audio] {status}", file=sys.stderr)
        self._q.put(indata.copy())

    @staticmethod
    def _rms(block) -> float:
        import numpy as np

        return float(np.sqrt(np.mean(np.square(block), dtype="float64")))

    def _drain(self) -> None:
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def flush(self) -> None:
        """Discard buffered audio.

        Must be called after any playback, otherwise the next turn starts by
        transcribing the assistant's own voice out of the speakers.
        """
        self._drain()

    def calibrate(self, seconds: float = 1.0) -> None:
        import numpy as np

        self._drain()
        levels = []
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                levels.append(self._rms(self._q.get(timeout=1.0)))
            except queue.Empty:
                break
        # The 20th percentile, not the median: room noise is intermittent, so
        # the quiet gaps between a cough and a passing car are the real floor.
        # A median gets dragged up by any transient - or by this machine still
        # speaking its last reply - and that inflates the threshold.
        self.noise_floor = float(np.percentile(levels, 20)) if levels else 0.0
        # A quiet room calibrates near zero, and a floor of 0.004 then makes
        # every chair creak and passing car look like speech. The floor has to
        # hold regardless of how silent the calibration second happened to be.
        wanted = max(self.noise_floor * self.threshold_mult, self.min_level)
        # ... and the ceiling has to hold regardless of how LOUD it was.
        # Calibrating while the room is noisy - or worse, while this machine
        # is still speaking its last reply - yields a threshold no human voice
        # can cross, and the assistant goes silently deaf until restarted.
        # RMS cannot exceed 1.0, so anything near it is guaranteed deafness.
        self.threshold = min(wanted, self.max_level)
        if wanted > self.max_level:
            print(f"  calibration heard {self.noise_floor:.4f} - too loud to "
                  f"trust, so the threshold is capped at {self.max_level:.4f}")
            print("  (was something playing? restart it in a quiet moment)")
        print(f"  noise floor {self.noise_floor:.4f} -> "
              f"speech threshold {self.threshold:.4f}")

    def wait_for_speech(self, poll_blocks: int = 3,
                        timeout: float | None = None):
        """Block until someone starts talking, returning the pre-roll.

        With a timeout, returns None if nobody did - that is how the
        follow-up window ends and control goes back to the wake phrase.
        """
        self._drain()
        hot = 0
        recent: list = []
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if deadline is None:
                block = self._q.get()
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                try:
                    block = self._q.get(timeout=remaining)
                except queue.Empty:
                    return None
            recent.append(block)
            if len(recent) > 10:                       # ~300ms of pre-roll
                recent.pop(0)
            if self._rms(block) > self.threshold:
                hot += 1
                if hot >= poll_blocks:
                    return list(recent)
            else:
                hot = 0

    def wait_for_wake(self, gate, debug: bool = False):
        """Block until the wake phrase is heard acoustically.

        Nothing is returned: the wake audio itself must not reach Whisper,
        and whatever the user says next is still sitting in the queue.
        """
        self._drain()
        gate.reset()
        while True:
            block = self._q.get()
            score = gate.feed(block)
            if debug:
                level = self._rms(block)
                if score > 0.02 or level > self.threshold:
                    clip = "  CLIPPING" if level >= 0.99 else ""
                    print(f"  [wake] score {score:.3f}  level {level:.3f}"
                          f"{clip}")
            if score >= gate.threshold:
                gate.reset()
                return

    def record_until_silence(self, priming: list | None = None,
                             drain: bool = True):
        import numpy as np

        if not priming and drain:
            self._drain()
        blocks = list(priming or [])
        quiet = 0
        speech = 0
        give_up = max(self.silence_blocks * 3, self.no_speech_blocks)
        for _ in range(self.max_blocks):
            block = self._q.get()
            blocks.append(block)
            if self._rms(block) > self.threshold:
                quiet = 0
                speech += 1
            else:
                quiet += 1
                if speech >= self.min_speech_blocks and quiet >= self.silence_blocks:
                    break
                if speech < self.min_speech_blocks and quiet >= give_up:
                    return None
        if speech < self.min_speech_blocks:
            return None
        return np.concatenate(blocks, axis=0).reshape(-1)


def write_wav(path: str, audio) -> None:
    import numpy as np

    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------
# speech to text
# --------------------------------------------------------------------------
def detect_backend(requested: str) -> tuple[str, str]:
    """Return (device, compute_type) for faster-whisper.

    A GTX 1060 is Pascal: int8_float32 is the fastest thing it can actually do
    well, since fp16 throughput on that generation is poor.
    """
    if requested == "cpu":
        return "cpu", "int8"
    try:
        import ctranslate2

        count = ctranslate2.get_cuda_device_count()
    except Exception:                                  # noqa: BLE001
        count = 0
    if count > 0:
        return "cuda", "int8_float32"
    if requested == "cuda":
        print("  cuda requested but not available; falling back to cpu")
    return "cpu", "int8"


class Transcriber:
    def __init__(self, model: str = "small.en", device: str = "auto",
                 compute_type: str = "auto", language: str = "en") -> None:
        from faster_whisper import WhisperModel

        # `.en` builds physically do not contain other languages, so asking
        # one for Greek returns English noise rather than an error.
        self.language = language
        if language != "en" and model.endswith(".en"):
            model = model[:-3]
            print(f"  '{language}' needs a multilingual model; using "
                  f"'{model}' instead of the English-only build")
        self.last_language = language if language != "auto" else "en"

        resolved_device, resolved_compute = detect_backend(device)
        if compute_type != "auto":
            resolved_compute = compute_type
        print(f"  loading whisper '{model}' on {resolved_device} "
              f"({resolved_compute}) ...")
        try:
            self.model = WhisperModel(model, device=resolved_device,
                                      compute_type=resolved_compute)
            self.device = resolved_device
        except Exception as exc:                       # noqa: BLE001
            if resolved_device == "cpu":
                raise
            print(f"  gpu load failed ({exc}); retrying on cpu")
            self.model = WhisperModel(model, device="cpu", compute_type="int8")
            self.device = "cpu"

    def transcribe(self, audio) -> str:
        # None lets Whisper detect per utterance, which is what makes
        # switching between Greek and English mid-conversation work.
        forced = None if self.language == "auto" else self.language
        segments, info = self.model.transcribe(
            audio, language=forced, beam_size=1, vad_filter=True,
            condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segments).strip()
        detected = getattr(info, "language", None)
        if detected:
            self.last_language = detected
        return text


# --------------------------------------------------------------------------
# brains
# --------------------------------------------------------------------------
class HubBrain:
    """Shared brain on the hub. Conversation state is common to all devices."""

    name = "hub"

    def __init__(self, hub: str, device: str, timeout: float = 200.0) -> None:
        self.hub = hub
        self.device = device
        self.timeout = timeout

    def ask(self, prompt: str) -> str:
        data = protocol.call(self.hub, "/ask",
                             {"device": self.device, "text": prompt},
                             timeout=self.timeout)
        reply = (data.get("reply") or "").strip()
        if not data.get("ok"):
            raise RuntimeError(reply or "hub could not answer")
        return reply

    def reset(self) -> None:
        protocol.call(self.hub, "/reset", {}, timeout=10)


class LocalClaudeBrain:
    """Standalone `claude` on this machine. No hub, no sharing."""

    name = "local-claude"

    def __init__(self, model: str | None = None, timeout: int = 180,
                 dirs: list | None = None,
                 system_prompt: str = VOICE_SYSTEM_PROMPT) -> None:
        if shutil.which("claude") is None:
            raise RuntimeError(
                "`claude` not found on PATH. Install Claude Code and run "
                "`claude login`, or point this client at a hub.")
        self.model = model
        self.timeout = timeout
        # Without this the brain can only see the folder jarvis was started
        # from, so "what's in my thesis chapter" fails from the kitchen.
        self.dirs = [d for d in (dirs or []) if os.path.isdir(d)]
        self.system_prompt = system_prompt
        self.session_id: str | None = None

    def _command(self, prompt: str) -> list[str]:
        cmd = ["claude", "-p", prompt, "--output-format", "json",
               "--append-system-prompt", self.system_prompt]
        for path in self.dirs:
            cmd += ["--add-dir", path]
        if self.model:
            cmd += ["--model", self.model]
        if self.session_id:
            cmd += ["--resume", self.session_id]
        return cmd

    def ask(self, prompt: str) -> str:
        proc = subprocess.run(self._command(prompt), capture_output=True,
                              text=True, timeout=self.timeout)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[:400]
            raise RuntimeError(f"claude exited {proc.returncode}: {detail}")
        return self._parse(proc.stdout)

    def _parse(self, stdout: str) -> str:
        stdout = (stdout or "").strip()
        if not stdout:
            raise RuntimeError("claude returned no output")
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            return stdout
        if isinstance(payload, list):
            payload = next((m for m in reversed(payload)
                            if isinstance(m, dict) and m.get("type") == "result"),
                           payload[-1] if payload else {})
        if not isinstance(payload, dict):
            return str(payload)
        if payload.get("session_id"):
            self.session_id = payload["session_id"]
        if payload.get("is_error"):
            raise RuntimeError(f"claude error: {payload.get('result')}")
        for key in ("result", "text", "response"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return stdout

    def reset(self) -> None:
        self.session_id = None


class OllamaBrain:
    name = "ollama"

    def __init__(self, model: str = "qwen3:4b",
                 host: str = "http://127.0.0.1:11434",
                 timeout: int = 120, history_turns: int = 8,
                 system_prompt: str = VOICE_SYSTEM_PROMPT) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.history_turns = history_turns
        self.system_prompt = system_prompt
        self.history: list[dict] = []

    def ask(self, prompt: str) -> str:
        import urllib.error
        import urllib.request

        self.history.append({"role": "user", "content": prompt})
        messages = [{"role": "system", "content": self.system_prompt}]
        messages += self.history[-self.history_turns * 2:]
        body = json.dumps({"model": self.model, "messages": messages,
                           "stream": False}).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.URLError as exc:
            self.history.pop()
            raise RuntimeError(f"cannot reach ollama at {self.host}: {exc}") from exc
        answer = (payload.get("message") or {}).get("content", "").strip()
        if not answer:
            self.history.pop()
            raise RuntimeError("ollama returned an empty reply")
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def reset(self) -> None:
        self.history.clear()


def build_brain(args, device_name: str):
    prompt = system_prompt_for(args.language)
    if args.brain == "ollama":
        return OllamaBrain(model=args.ollama_model, host=args.ollama_host,
                           system_prompt=prompt)
    if args.brain == "local":
        return LocalClaudeBrain(model=args.claude_model, dirs=args.brain_dir,
                                system_prompt=prompt)
    return HubBrain(args.hub, device_name)


def build_gate(args):
    """Acoustic wake word, or None to fall back to matching the transcript.

    'auto' must degrade quietly: openwakeword is an optional dependency and a
    missing model should cost the user the gate, not the assistant.
    """
    if args.wake_model in ("none", "", None):
        return None
    # Every pretrained openWakeWord model is English. Measured: "Έι τζάρβις"
    # scores 0.069 against hey_jarvis where English "hey jarvis" scores 0.712,
    # so leaving the gate on for Greek means it simply never wakes. Fall back
    # to matching the transcript, which does work in any language.
    if args.wake_model == "auto" and args.language not in ("en", "auto"):
        print(f"  no acoustic wake model exists for '{args.language}'; "
              f"matching the transcript instead")
        print(f"  (say '{args.wake_word}' at the start of a sentence)")
        return None
    name = "hey_jarvis" if args.wake_model == "auto" else args.wake_model
    try:
        import wakeword

        return wakeword.WakeWord(model=name, threshold=args.wake_threshold)
    except Exception as exc:                           # noqa: BLE001
        if args.wake_model != "auto":
            raise
        print(f"  acoustic wake word unavailable ({exc})")
        print("  falling back to matching the transcript")
        return None


# --------------------------------------------------------------------------
# hub agent - registration, remote actions, pushed speech
# --------------------------------------------------------------------------
class HubAgent(threading.Thread):
    """Keeps this device registered and serves actions asked of it."""

    def __init__(self, hub: str, device: str, caps: Capabilities,
                 on_speech, mac: str = "") -> None:
        # `daemon` is a property on Thread, so a `daemon = True` class
        # attribute only shadows the getter - `_daemonic` stays False and the
        # interpreter blocks on this thread at exit. It has to be set here.
        super().__init__(name="hub-agent", daemon=True)
        self.hub = hub
        self.device = device
        self.caps = caps
        self.on_speech = on_speech
        self.mac = mac
        self.stop_event = threading.Event()
        self.connected = False
        self._last_register = 0.0

    # -- public ------------------------------------------------------------
    def stop(self) -> None:
        self.stop_event.set()

    def register_once(self) -> bool:
        try:
            protocol.call(self.hub, "/register",
                          {"device": self.device,
                           "platform": current_platform(),
                           "capabilities": self.caps.describe(),
                           "mac": self.mac},
                          timeout=10)
        except protocol.HubError as exc:
            if self.connected:
                print(f"  [hub] lost connection: {exc}")
            self.connected = False
            return False
        if not self.connected:
            print(f"  [hub] registered as '{self.device}' "
                  f"with {len(self.caps.names())} actions")
        self.connected = True
        self._last_register = time.monotonic()
        return True

    # -- worker ------------------------------------------------------------
    def run(self) -> None:
        speech_thread = threading.Thread(target=self._speech_loop,
                                         name="hub-speech", daemon=True)
        speech_thread.start()
        backoff = 2.0
        while not self.stop_event.is_set():
            if not self.connected or (
                    time.monotonic() - self._last_register
                    >= protocol.HEARTBEAT_SECONDS):
                if not self.register_once():
                    self.stop_event.wait(backoff)
                    backoff = min(backoff * 2, 30.0)
                    continue
                backoff = 2.0
            try:
                jobs = protocol.call(
                    self.hub, f"/jobs?device={quote(self.device)}&wait=10",
                    timeout=25).get("jobs", [])
            except protocol.HubError:
                self.connected = False
                continue
            for job in jobs:
                # One malformed job must never take the worker down with it:
                # the device would stay registered but answer nothing, and
                # every dispatch to it would time out until the process is
                # restarted.
                try:
                    self._run_job(job)
                except Exception as exc:               # noqa: BLE001
                    print(f"  [hub] job failed: {exc}")

    def _run_job(self, job: dict) -> None:
        action = job.get("action", "")
        arg = job.get("arg", "")
        print(f"  [hub] running '{action}' for another device")
        ok, output = self.caps.run(action, arg)
        try:
            protocol.call(self.hub, "/result",
                          {"id": job.get("id"), "ok": ok, "output": output},
                          timeout=15)
        except protocol.HubError as exc:
            print(f"  [hub] could not return result: {exc}")

    def _speech_loop(self) -> None:
        while not self.stop_event.is_set():
            if not self.connected:
                self.stop_event.wait(2.0)
                continue
            try:
                texts = protocol.call(
                    self.hub, f"/speech?device={quote(self.device)}&wait=20",
                    timeout=35).get("texts", [])
            except protocol.HubError:
                self.stop_event.wait(2.0)
                continue
            for text in texts:
                print(f"  [hub] message for you: {text}")
                try:
                    self.on_speech(text)
                except Exception as exc:               # noqa: BLE001
                    print(f"  [hub] could not speak: {exc}")


# --------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------
def run(args) -> int:
    device_name = args.name or protocol.default_device_name()
    print(f"jarvis - {device_name} ({current_platform()})")

    transcriber = Transcriber(args.whisper_model, args.stt_device,
                              args.compute_type, language=args.language)
    voice = None if args.stt_only else build_voice(args)
    brain = None if args.stt_only else build_brain(args, device_name)
    if brain:
        print(f"  brain: {brain.name}")
    if voice:
        print(f"  voice: {voice.name}")

    # Push-to-talk is already deliberate, and phase 0 should print everything.
    gate = None if args.stt_only or args.mode == "enter" else build_gate(args)
    if gate:
        print(f"  wake word: '{gate.model_name}' heard acoustically "
              f"(threshold {gate.threshold})")
    if args.language != "en":
        print(f"  language: {args.language} "
              f"(replies in the language you speak)")
    if not args.stt_only and args.follow_up > 0:
        print(f"  follow-up: {args.follow_up:.0f}s after each reply, "
              f"no wake phrase needed")

    # Used only to clean the wake phrase back off the front of a command the
    # gate already accepted - never to decide whether to answer.
    gate_strip = wake_variants(args.wake_word) if gate else ()

    # The transcript match is the fallback path only.
    wake = () if args.stt_only or args.mode == "enter" or gate \
        else wake_variants(args.wake_word)
    if wake:
        print(f"  wake word: {args.wake_word} (start a sentence with it)")

    agent = None
    with Microphone(device=args.device, silence_ms=args.silence_ms,
                    max_seconds=args.max_seconds,
                    threshold_mult=args.threshold_mult,
                    min_level=args.min_level,
                    max_level=args.max_level) as mic:

        def transcribe(audio) -> tuple[str, float]:
            """Text and elapsed ms. Empty text for silence or an unreadable
            fragment - the caller treats both the same way."""
            if audio is None:
                return "", 0.0
            started = time.monotonic()
            said = transcriber.transcribe(audio)
            return said, (time.monotonic() - started) * 1000

        def speak(text: str) -> None:
            if voice:
                # Read the reply in the language it was actually spoken in,
                # which for --language auto changes turn by turn.
                voice.speak(text, lang=transcriber.last_language)
                mic.flush()
                # our own voice through the speakers can score as the wake
                # phrase, so the detector starts each turn from clean state
                if gate:
                    gate.reset()

        if args.hub and not args.no_agent and not args.stt_only:
            caps = Capabilities(speak=speak, allow_shell=args.allow_shell,
                                shell_allowlist=args.shell_allow)
            agent = HubAgent(args.hub, device_name, caps, speak, mac=args.mac)
            agent.register_once()
            agent.start()

        mic.calibrate(args.calibrate_seconds)
        print("\nready. speak when you like - ctrl-c to quit.\n")
        turns = 0
        follow_up = False
        try:
            while True:
                priming = None
                woken = False                          # came in via the gate
                if args.mode == "enter":
                    input("[enter to talk] ")
                elif follow_up:
                    # Straight after a reply, carry on the conversation
                    # without making the user say the phrase again.
                    follow_up = False
                    print(f"  listening for a follow-up "
                          f"({args.follow_up:.0f}s) ...")
                    priming = mic.wait_for_speech(timeout=args.follow_up)
                    if priming is None:
                        print("  (no follow-up)\n")
                        continue
                elif gate:
                    print(f"  waiting for '{gate.model_name}' ...")
                    mic.wait_for_wake(gate, debug=args.wake_debug)
                    print("  wake phrase heard")
                    woken = True
                else:
                    priming = mic.wait_for_speech()
                print("  listening ...")
                # after a wake phrase the command is already arriving, so the
                # queue must not be drained out from under it
                audio = mic.record_until_silence(priming, drain=not woken)
                text, stt_ms = transcribe(audio)

                if gate:
                    # Two reasons the phrase lands in a recording: the gate
                    # fires on the last syllable so its tail bleeds in, and
                    # in a follow-up window people say it again out of habit.
                    # Absence is fine either way - unlike the transcript
                    # fallback, something already decided this was for us.
                    bled = strip_wake_word(text, gate_strip)
                    if bled is not None:
                        text = bled
                # Woken with nothing usable after the phrase - whether it
                # recorded silence, a fragment Whisper could not read, or the
                # phrase alone. All three mean the same thing to the user, so
                # prompt once instead of making them say it again.
                if woken and not text:
                    print("  (wake phrase only)")
                    speak("Yes?")
                    text, stt_ms = transcribe(mic.record_until_silence())

                if not text:
                    print("  (nothing caught)\n")
                    continue
                print(f"  you [{stt_ms:.0f}ms]: {text}")

                if args.save_audio and audio is not None:
                    path = os.path.join(tempfile.gettempdir(),
                                        f"jarvis-{int(time.time())}.wav")
                    write_wav(path, audio)
                    print(f"  saved {path}")

                if wake:
                    command = strip_wake_word(text, wake)
                    if command is None:
                        print("  (not addressed to me - ignored)\n")
                        continue
                    if not command:
                        print("  (wake word only)")
                        speak("Yes?")
                        print()
                        continue
                    text = command

                if brain is None:
                    print()
                    continue

                if text.strip().lower().rstrip(".!?") in RESET_PHRASES:
                    try:
                        brain.reset()
                        print("  context cleared")
                        speak("Context cleared.")
                    except Exception as exc:           # noqa: BLE001
                        print(f"  could not clear context: {exc}")
                    print()
                    continue

                started = time.monotonic()
                try:
                    reply = brain.ask(text)
                except Exception as exc:               # noqa: BLE001
                    print(f"  brain error: {exc}")
                    speak("Sorry, I could not reach the brain.")
                    print()
                    continue
                llm_ms = (time.monotonic() - started) * 1000
                print(f"  jarvis [{llm_ms:.0f}ms]: {reply}")
                speak(reply)
                turns += 1
                # speak() has already flushed the buffered audio, so the
                # window starts after our own voice, not during it
                follow_up = args.follow_up > 0
                print()

                if args.once or (args.turns and turns >= args.turns):
                    return 0
        except KeyboardInterrupt:
            print("\nbye.")
            return 0
        finally:
            if agent:
                agent.stop()


def parse_args(argv=None):
    home = os.path.expanduser("~")
    p = argparse.ArgumentParser(description="jarvis voice client")

    p.add_argument("--name", default=None,
                   help="device name on the hub (default: hostname)")
    p.add_argument("--mode", choices=["auto", "enter"], default="auto")
    p.add_argument("--stt-only", action="store_true",
                   help="phase 0 - transcribe and print only")
    p.add_argument("--once", action="store_true")
    p.add_argument("--turns", type=int, default=0)
    p.add_argument("--save-audio", action="store_true")
    p.add_argument("--wake-model", default="auto",
                   help="acoustic wake word model: 'auto' (hey_jarvis if "
                        "openwakeword is installed, else fall back to "
                        "matching the transcript), 'none' to force the "
                        "transcript path, or a model name / .onnx path")
    # openWakeWord suggests 0.5, but that is a starting point rather than a
    # verdict - it is per-voice. Measured here, a real speaker saying the
    # phrase normally peaks around 0.4-0.53, so 0.5 rejects most genuine
    # attempts. Unrelated speech scores 0.000, so there is plenty of room.
    p.add_argument("--wake-threshold", type=float, default=0.3,
                   help="0-1; lower catches more, and more false wakes "
                        "(run --wake-debug to see what your voice scores)")
    p.add_argument("--follow-up", type=float, default=8.0, metavar="SECONDS",
                   help="after a reply, keep listening this long for a "
                        "follow-up without the wake phrase; 0 to always "
                        "require it")
    p.add_argument("--wake-debug", action="store_true",
                   help="print the wake score and mic level while listening, "
                        "so you can see what your voice actually scores")
    # None means "follow --language"; an explicit value always wins.
    p.add_argument("--wake-word", default=None,
                   help="fallback transcript match, used only when no acoustic "
                        "gate is running; pass '' to answer everything "
                        "(ignored with --wake-model, --mode enter, --stt-only)")

    p.add_argument("--device", default=None, help="input device index or name")
    p.add_argument("--silence-ms", type=int, default=700)
    p.add_argument("--max-seconds", type=float, default=30.0)
    p.add_argument("--threshold-mult", type=float, default=4.0,
                   help="speech threshold = noise floor x this")
    p.add_argument("--min-level", type=float, default=0.01,
                   help="absolute floor for the speech threshold. Raise it if "
                        "room noise keeps starting a recording; lower it if a "
                        "quiet voice gets missed")
    p.add_argument("--max-level", type=float, default=0.04,
                   help="ceiling for the speech threshold, so a calibration "
                        "taken in a noisy moment cannot leave it deaf")
    p.add_argument("--calibrate-seconds", type=float, default=1.0)

    p.add_argument("--language", default="en", metavar="CODE",
                   help="what you will speak: 'en', 'el' for Greek, any "
                        "Whisper code, or 'auto' to detect each utterance and "
                        "reply in the same language. Non-English switches off "
                        "the English-only Whisper build automatically")
    p.add_argument("--whisper-model", default="small.en")
    p.add_argument("--stt-device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--compute-type", default="auto")

    p.add_argument("--brain", choices=["hub", "local", "ollama"], default="hub")
    p.add_argument("--hub", default=protocol.DEFAULT_HUB)
    p.add_argument("--no-agent", action="store_true",
                   help="use the hub's brain but do not expose this device")
    p.add_argument("--mac", default="",
                   help="this machine's MAC, so the hub can wake it")
    p.add_argument("--allow-shell", action="store_true",
                   help="enable the shell action (still allowlisted)")
    p.add_argument("--shell-allow", action="append", default=[],
                   metavar="COMMAND", help="exact command allowed, repeatable")
    p.add_argument("--claude-model", default=None)
    p.add_argument("--brain-dir", action="append", metavar="PATH",
                   default=[home],
                   help="directory the local brain may read, repeatable. "
                        "Defaults to your home folder so it can reach any "
                        "project without being restarted somewhere else")
    p.add_argument("--ollama-model", default="qwen3:4b")
    p.add_argument("--ollama-host",
                   default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))

    p.add_argument("--tts", choices=["auto", "kokoro", "system", "none"],
                   default="auto")
    # None means "follow --language"; an explicit value always wins.
    p.add_argument("--say-voice", default=None,
                   help="macOS voice name. Defaults to Daniel for English, "
                        "Melina for Greek")
    p.add_argument("--say-rate", type=int, default=195)
    p.add_argument("--sapi-voice", default="")
    p.add_argument("--sapi-rate", type=int, default=1)
    p.add_argument("--kokoro-model",
                   default=os.path.join(home, ".jarvis", "kokoro-v1.0.onnx"))
    p.add_argument("--kokoro-voices",
                   default=os.path.join(home, ".jarvis", "voices-v1.0.bin"))
    p.add_argument("--kokoro-speaker", default="bm_george")

    args = p.parse_args(argv)
    if args.brain != "hub":
        args.hub = ""
    # Only default the wake word - `--wake-word ''` deliberately means "answer
    # everything", so an explicit empty string has to survive.
    if args.wake_word is None:
        args.wake_word = WAKE_WORD_BY_LANGUAGE.get(args.language, "jarvis")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except ImportError as exc:
        print(f"missing dependency: {exc}\nrun: pip install -r requirements.txt",
              file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
