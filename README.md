# jarvis: a voice assistant that runs across several machines

A personal, Jarvis-style voice assistant with a single "brain" that serves several machines. Speak to it on the laptop, walk to the desktop, and continue the same conversation. Either machine can also inspect, speak on, or wake the other.

```
MacBook (mic, Whisper, voice)  ─┐
                                ├─ LAN / Tailscale ─►  hub (always-on server)
Windows desktop (mic, Whisper) ─┘                       ├─ one shared Claude session
                                                        ├─ device registry
                                                        └─ cross-device actions
```

## Design

- **Local speech, shared brain.** Wake word, speech-to-text and text-to-speech run on each machine, which is where latency matters. Only text goes over the network.
- **Hub with only the standard library.** The hub (`hub.py`) uses nothing outside Python's standard library. It keeps the conversation, a registry of devices and a command bus.
- **Allow-listed actions.** Each machine accepts only actions from a fixed list (`capabilities.py`). The model's only way to act is a single controlled command (`jarvis_device.py`).
- **Acoustic wake word.** "Hey jarvis" is detected before Whisper runs, so speech recognition doesn't process every overheard sentence.
- **No extra running costs.** The hub uses an existing Claude subscription through `claude -p`.

## Components

| File | Runs on | Purpose |
|---|---|---|
| `hub.py` | always-on server | conversation, device registry, command bus |
| `jarvis.py` | each machine | mic → Whisper → hub → voice, plus the device agent |
| `wakeword.py` | each machine | acoustic wake-word gate (openWakeWord) |
| `voice.py` | each machine | TTS: Kokoro, macOS `say` or Windows SAPI |
| `capabilities.py` | each machine | the fixed list of allowed actions |
| `jarvis_device.py` | hub | the only command the model can run |
| `protocol.py` | everywhere | shared HTTP helper |
| `jarvisctl` | each machine | start / stop / status / logs |

## Tech

Python 3, faster-whisper, openWakeWord, sounddevice, Kokoro TTS (optional), Claude Code CLI, pytest

## Getting started

- [`SETUP.md`](SETUP.md): installation (hub, then each client)
- [`RUNBOOK.md`](RUNBOOK.md): day-to-day operation

To test one machine on its own, without a hub:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python jarvis.py --stt-only
```

Run the tests:

```bash
pytest
```
