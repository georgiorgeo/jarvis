"""Text-to-speech backends, in preference order per platform.

Kokoro (best quality, cross-platform) -> macOS `say` / Windows SAPI -> nothing.
Playback is serialised behind a lock so a pushed message from another device
cannot overlap a local reply.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading

from capabilities import current_platform, escape_powershell


class Voice:
    name = "none"

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def speak(self, text: str, lang: str | None = None) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            self._speak(text, lang)

    def _speak(self, text: str, lang: str | None = None) -> None:
        raise NotImplementedError


# macOS voice per language. Whisper reports two-letter codes, so key on those.
SAY_VOICE_BY_LANGUAGE = {
    "en": "Daniel",       # en_GB male
    "el": "Melina",       # el_GR, the only Greek voice macOS ships
}


class SayVoice(Voice):
    """macOS built-in. Zero setup."""

    name = "say"

    def __init__(self, voice: str = "Daniel", rate: int = 195,
                 by_language: dict | None = None) -> None:
        super().__init__()
        if shutil.which("say") is None:
            raise RuntimeError("`say` not available (macOS only)")
        self.voice = voice
        self.rate = rate
        # Reading a Greek reply with an English voice produces something no
        # Greek speaker can follow, so the voice follows the language.
        self.by_language = by_language or {}

    def voice_for(self, lang: str | None) -> str:
        return self.by_language.get((lang or "").lower(), self.voice)

    def _speak(self, text: str, lang: str | None = None) -> None:
        subprocess.run(["say", "-v", self.voice_for(lang), "-r",
                        str(self.rate), text], check=False)


class SapiVoice(Voice):
    """Windows built-in speech via PowerShell. Zero setup, robotic."""

    name = "sapi"

    def __init__(self, voice: str = "", rate: int = 1) -> None:
        super().__init__()
        self.exe = shutil.which("powershell") or shutil.which("pwsh")
        if not self.exe:
            raise RuntimeError("powershell not found (Windows only)")
        self.voice = voice
        self.rate = max(-10, min(10, rate))

    def _speak(self, text: str, lang: str | None = None) -> None:
        safe = escape_powershell(text)
        script = ("Add-Type -AssemblyName System.Speech; "
                  "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"$s.Rate = {self.rate}; ")
        if self.voice:
            script += f"$s.SelectVoice('{escape_powershell(self.voice)}'); "
        script += f"$s.Speak('{safe}')"
        subprocess.run([self.exe, "-NoProfile", "-NonInteractive", "-Command",
                        script], check=False,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


class KokoroVoice(Voice):
    """Kokoro 82M via kokoro-onnx. Same voice on every machine."""

    name = "kokoro"

    def __init__(self, model_path: str, voices_path: str,
                 voice: str = "bm_george", speed: float = 1.05) -> None:
        super().__init__()
        for path in (model_path, voices_path):
            if not os.path.exists(path):
                raise RuntimeError(f"kokoro asset missing: {path}")
        from kokoro_onnx import Kokoro

        self.kokoro = Kokoro(model_path, voices_path)
        self.voice = voice
        self.speed = speed

    def _speak(self, text: str, lang: str | None = None) -> None:
        import sounddevice as sd

        samples, rate = self.kokoro.create(text, voice=self.voice,
                                           speed=self.speed, lang="en-us")
        sd.play(samples, rate)
        sd.wait()


def build_voice(args, plat: str | None = None) -> Voice | None:
    """Pick a backend. `auto` tries Kokoro, then the platform default."""
    plat = plat or current_platform()
    language = getattr(args, "language", "en")
    if args.tts == "none":
        return None
    # Kokoro's voices are English-only, so it cannot read a Greek reply at
    # all - the system voice is the only workable choice there.
    if args.tts in ("kokoro", "auto") and language == "en":
        try:
            return KokoroVoice(args.kokoro_model, args.kokoro_voices,
                               voice=args.kokoro_speaker)
        except Exception as exc:                       # noqa: BLE001
            if args.tts == "kokoro":
                raise
            print(f"  kokoro unavailable ({exc}); using the system voice")
    elif args.tts == "kokoro" and language != "en":
        raise RuntimeError(
            f"kokoro has no '{language}' voice; use --tts system")
    if args.tts == "system" or args.tts == "auto":
        if plat == "macos":
            # An explicit --say-voice wins; otherwise follow the language.
            chosen = args.say_voice or SAY_VOICE_BY_LANGUAGE.get(
                language, "Daniel")
            return SayVoice(voice=chosen, rate=args.say_rate,
                            by_language=SAY_VOICE_BY_LANGUAGE)
        if plat == "windows":
            return SapiVoice(voice=args.sapi_voice, rate=args.sapi_rate)
        if shutil.which("espeak-ng") or shutil.which("espeak"):
            return EspeakVoice()
    raise RuntimeError(f"no text-to-speech backend available for {plat}")


class EspeakVoice(Voice):
    name = "espeak"

    def _speak(self, text: str, lang: str | None = None) -> None:
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        subprocess.run([exe, text], check=False)
