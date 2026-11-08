# jarvis — operating it

Day-to-day commands. For installation details see SETUP.md.

---

## Step 0 — get the files onto the machines

Download the files from the chat into `~/Developer/jarvis` on the Mac.
Later, copy the same folder to the Windows desktop and to the server.

---

## Step 1 — Mac alone, no hub (do this first)

Proves the microphone, Whisper and the voice all work before any networking
exists to confuse the picture.

```bash
cd ~/Developer/jarvis
brew install portaudio
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python jarvis.py --stt-only          # phase 0: speak, see your words printed
```

First run downloads the Whisper model (~500 MB) and macOS asks for microphone
permission. Say a few sentences. When the transcript is reliable:

```bash
python jarvis.py --brain local       # full loop, talks back
```

Requires `claude login` to have been done once on this Mac.

**If this doesn't work, nothing downstream will.** Fix it here.

---

## Step 2 — add the hub

The hub is what makes the two machines share one conversation. It needs
`claude` installed and logged in on whatever machine runs it.

Fastest test: run the hub on the Mac itself.

```bash
# terminal 1
export JARVIS_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(24))")
echo $JARVIS_TOKEN                   # write this down, all machines need it
python3 hub.py --bind 0.0.0.0 --port 8765

# terminal 2
export JARVIS_TOKEN=<the value above>
python jarvis.py --hub http://127.0.0.1:8765
```

Proper setup: move the hub to `your-server` and point clients at
`http://your-server:8765`. Same commands, different machine.

Put the token in your shell profile so you stop retyping it:

```bash
echo 'export JARVIS_TOKEN=<value>' >> ~/.zshrc
```

Forgetting the token is the single most common failure. It shows up as
`hub 401`.

---

## Step 3 — the Windows desktop

```powershell
cd $HOME\Developer\jarvis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

$env:JARVIS_TOKEN = "<same token>"
python jarvis.py --stt-only                          # phase 0 here too
python jarvis.py --hub http://your-server:8765 --name tower
```

Set it permanently so new terminals have it:

```powershell
[Environment]::SetEnvironmentVariable("JARVIS_TOKEN", "<value>", "User")
```

---

## Daily operation

Start the client on whichever machine you're at and say **"hey jarvis"**, then
your command — either in one breath ("hey jarvis, what's the desktop doing")
or after the "Yes?" prompt. No key to press.

The wake phrase is detected in the audio itself, so nothing you say is
transcribed until you've said it. Tuning:

```bash
./jarvisctl start --wake-threshold 0.4     # more sensitive, more false wakes
./jarvisctl start --wake-model none        # off: match the transcript instead
```

`--wake-model none` falls back to the old behaviour — Whisper transcribes
everything it hears and then discards whatever didn't start with "jarvis".

### Running it in the background

`./jarvisctl start` detaches it, so it keeps listening after you close the
terminal:

```bash
cd ~/Developer/jarvis
./jarvisctl start          # launch detached (defaults to --brain local)
./jarvisctl status         # alive?
./jarvisctl logs           # follow what it hears; ctrl-c only stops watching
./jarvisctl stop           # kill it
./jarvisctl restart        # stop, then start
```

Anything after `start` goes straight to `jarvis.py`:

```bash
./jarvisctl start --hub http://your-server:8765 --say-voice Daniel
```

The log lives at `~/.jarvis/jarvis.log`, the pid at `~/.jarvis/jarvis.pid`.

| you say | what happens |
|---|---|
| "hey jarvis, <anything>" | answered out loud, on the machine you spoke to |
| "what did I just ask you" | works from either machine — one shared session |
| "what's the desktop doing" | status and uptime from the other machine |
| "how much space is left on the desktop" | disk report |
| "what's the GPU at" | `nvidia-smi` summary, Windows only |
| "lock the desktop" | locks it |
| "tell the desktop dinner is ready" | speaks aloud on the *other* machine |
| "wake the desktop" | magic packet from the hub |
| "new chat" | clears the shared conversation |
| Ctrl-C | quit |

Device names are matched loosely — "laptop", "the mac", "desktop", "pc" all
resolve to the right machine.

---

## Checking on it

```bash
curl -s http://your-server:8765/health                       # hub alive?
curl -s -H "X-Jarvis-Token: $JARVIS_TOKEN" \
     http://your-server:8765/devices | python3 -m json.tool   # who's connected?
```

A device shows `"online": false` about a minute after its client stops.

---

## Useful flags

```bash
python jarvis.py --mode enter          # press enter to talk instead of auto-listen
python jarvis.py --threshold-mult 5    # it keeps triggering on room noise
python jarvis.py --silence-ms 1000     # it cuts you off mid-sentence
python jarvis.py --whisper-model base.en   # faster, less accurate
python jarvis.py --tts none            # read replies instead of hearing them
python jarvis.py --save-audio          # dump wavs to inspect what it actually heard
python jarvis.py --no-agent            # use the shared brain, but hide this
                                       # machine from the other one
python jarvis.py --stt-device cpu      # skip the GPU on Windows
python -c "import sounddevice; print(sounddevice.query_devices())"   # pick --device
```

---

## When something breaks

| symptom | cause |
|---|---|
| `hub 401` | token missing or different on this machine |
| `cannot reach hub` | hub not running, or wrong hostname — try the IP |
| it hears itself and loops | shouldn't happen; if it does, lower speaker volume and report it |
| triggers on background noise | raise `--threshold-mult` |
| cuts you off mid-sentence | raise `--silence-ms` |
| transcript is garbage | wrong input device — check `query_devices()` |
| "no device called tower" | that client isn't running, or `--name` differs |
| desktop "did not answer" | its client is running but wedged; restart it |
| replies take 5+ seconds | expected until phase 2 adds streaming |

Nothing here is destructive. If a machine misbehaves, Ctrl-C the client and
start it again — the hub keeps the conversation.

---

## Not built yet

- No barge-in — while it's speaking it isn't listening.
- No autostart at login — `./jarvisctl start` is manual. That's phase 5.
- English only.
