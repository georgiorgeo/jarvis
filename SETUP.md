# jarvis — shared brain across the MacBook and the Windows desktop

```
MacBook (mic, Whisper, voice)  ─┐
                                ├─ LAN / Tailscale ─►  hub on your-server
Windows desktop (mic, Whisper) ─┘                       ├─ one Claude session
                                                        ├─ device registry
                                                        └─ cross-device actions
```

One conversation, two microphones. Ask on the laptop, walk to the desktop,
say "what did I just ask you" — same session. Either machine can inspect,
speak on, or wake the other.

Speech-to-text and text-to-speech stay local on each machine, because that's
where latency lives. Only text crosses the network.

Cost: nothing recurring. `claude -p` on the hub draws from the Claude
subscription you already pay for.

---

## Files

| file | runs on | what it is |
|---|---|---|
| `hub.py` | the always-on box | brain, registry, command bus. Stdlib only — no pip install |
| `jarvis.py` | each machine | mic → Whisper → hub → voice, plus the device agent |
| `capabilities.py` | each machine | the fixed list of actions a machine will perform |
| `voice.py` | each machine | Kokoro / macOS `say` / Windows SAPI |
| `wakeword.py` | each machine | acoustic "hey jarvis" gate, ahead of Whisper |
| `jarvisctl` | each machine | start/stop/status/logs for the background client |
| `jarvis_device.py` | the hub | the only command the model is allowed to run |
| `protocol.py` | everywhere | shared HTTP helper |

---

## 1. The hub

Put it on `your-server` — it's the only machine that's always on, and it
keeps the Claude login in exactly one place.

```bash
mkdir -p /srv/jarvis && cd /srv/jarvis      # your usual convention
# copy hub.py, jarvis_device.py, protocol.py, capabilities.py here

claude --version && claude login            # once, as the user that runs the hub

# one shared secret for all three machines
python3 -c "import secrets; print(secrets.token_urlsafe(24))"
export JARVIS_TOKEN=<that value>

python3 hub.py --bind 0.0.0.0 --port 8765 \
  --mac tower=AA:BB:CC:DD:EE:FF \
  --broadcast 192.168.2.255
```

It refuses to listen on a network interface without `JARVIS_TOKEN` set — the
hub can run actions on your machines, so an open port is not an option.

`--mac` is what makes "wake the desktop" work. Get the address with
`ipconfig /all` on Windows (the "Physical Address" of the ethernet adapter),
and enable Wake-on-LAN in both the BIOS and the adapter's driver properties.

Start it properly once you're happy:

```bash
sudo tee /etc/systemd/system/jarvis-hub.service >/dev/null <<'EOF'
[Unit]
Description=jarvis hub
After=network-online.target

[Service]
User=giorgos
WorkingDirectory=/srv/jarvis
Environment=JARVIS_TOKEN=<your token>
ExecStart=/usr/bin/python3 /srv/jarvis/hub.py --bind 0.0.0.0 --port 8765
Restart=always

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl enable --now jarvis-hub
```

Clients reconnect on their own when the hub restarts, so `Restart=always` is
safe.

**Don't want a hub yet?** `python jarvis.py --brain local` keeps everything on
one machine, exactly as before. Nothing else changes.

---

## 2. macOS client

```bash
cd ~/Developer/jarvis                      # not iCloud Drive
brew install portaudio
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export JARVIS_TOKEN=<same token>
python jarvis.py --stt-only                        # phase 0 first, always
python jarvis.py --hub http://your-server:8765  # full loop
```

Mic permission: System Settings → Privacy & Security → Microphone → enable
your terminal. Without it you get silent all-zero audio and no error message.

---

## 3. Windows client

```powershell
cd $HOME\Developer\jarvis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

No PortAudio install needed — the `sounddevice` wheel bundles it on Windows.

```powershell
$env:JARVIS_TOKEN = "<same token>"
python jarvis.py --stt-only
python jarvis.py --hub http://your-server:8765 --name tower --mac AA-BB-CC-DD-EE-FF
```

Mic permission: Settings → Privacy & security → Microphone → *Let desktop apps
access your microphone*.

### About the GTX 1060

The client auto-detects CUDA and picks `int8_float32` — deliberately not
`float16`, because Pascal cards have poor half-precision throughput. Expect
Whisper `small.en` to run several times faster there than on your M1's CPU;
the old i5 barely matters, since the brain is on the hub.

CUDA needs the NVIDIA driver plus the cuBLAS and cuDNN 9 DLLs on PATH. If
they're missing the client prints the load failure and falls back to CPU by
itself — it won't refuse to start. To skip the GPU entirely:

```powershell
python jarvis.py --stt-device cpu
```

### Voice on Windows

Kokoro if you install it (same voice on both machines, which is nicer than it
sounds), otherwise the built-in SAPI voice. Put `kokoro-v1.0.onnx` and
`voices-v1.0.bin` in `%USERPROFILE%\.jarvis\` and `pip install kokoro-onnx`.

---

## 4. What you can say

Once both are up, either machine handles:

- "what's the desktop doing" → status, uptime, top processes
- "how much space is left on the desktop" → disk
- "what's the GPU at" → `nvidia-smi` summary, Windows only
- "lock the desktop" / "put the desktop to sleep"
- "tell the desktop dinner is ready" → speaks aloud on the *other* machine
- "wake the desktop" → magic packet from the hub
- "new chat" → clears the shared conversation

The model discovers what exists by running `jarvis-device list`, so you don't
have to phrase things exactly. Device names are matched loosely: "laptop",
"the mac", "desktop", "pc" all resolve.

---

## 5. Security model

Worth understanding, because this crosses machines.

- **The model never sends a shell command to a device.** It names an action
  from `capabilities.py`; anything else is refused with the list of valid ones.
- **One allowlisted command.** The hub runs Claude with
  `--allowed-tools "Bash(jarvis-device:*)"` and `--permission-mode default`.
  Not `bypassPermissions`. Claude Code parses shell operators separately, so
  `jarvis-device list && rm -rf /` does not pass the allowlist.
- **Every hub request needs the token.** Only `/health` is open.
- **Free-form shell is off.** Turn it on per machine with `--allow-shell
  --shell-allow "docker ps" --shell-allow "uptime"`, and only those exact
  strings run.
- **`--max-turns 8`** bounds any tool loop; the brain call has a hard timeout.

To add an action, add it to `capabilities.py`. That file is the entire
authority boundary — nothing outside it can be triggered by voice.

---

## 6. Tests

```bash
pip install pytest
python -m pytest -q          # 103 tests, ~6s, no mic and no network
```

`test_system.py` boots a real hub process with a stubbed `claude`, registers
two real device agents, and drives the whole cross-device path — including
hub restart mid-conversation, auth rejection, dispatch timeouts, and the
allowlist refusing an invented action.

---

## 7. Where this goes next

- **Phase 2** — stream the reply so it starts speaking while the model is
  still writing. Biggest remaining latency win by far. Also barge-in, and
  swapping the energy VAD for Silero.
- ~~**Phase 3** — wake word (openWakeWord) instead of auto/enter mode.~~ Done:
  `wakeword.py` gates the mic on "hey jarvis" before Whisper ever runs.
  `--wake-model none` restores the old transcript matching.
- **Phase 4** — more tools on the hub: calendar, mail, `docker ps` on the
  server, uptime checks for whatever sites you host.
- **Phase 5** — `launchd` on the Mac, Task Scheduler on Windows, so both
  clients start at login.

## Known limits

- English only. `small.en` and Kokoro are English-only builds.
- No barge-in yet: while it's speaking, it isn't listening. Buffered audio is
  flushed after playback so it can never hear itself.
- Energy-based endpointing wants a reasonably quiet room; raise
  `--threshold-mult` if a fan keeps triggering it.
- One conversation is shared by all devices, by design. Two people talking to
  two machines at once will interleave — the hub serialises turns but does not
  separate them.
- Away from home the hub needs Tailscale; with Starlink's CGNAT there's no
  port-forward alternative. On the LAN it works today.
