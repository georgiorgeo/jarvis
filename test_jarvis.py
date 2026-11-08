"""Offline checks for the client: brains, voice selection, escaping, audio."""

import json
import os
import subprocess
import sys
import time
import types

import pytest

import capabilities
import jarvis
import voice as voice_mod


# -- argument parsing ------------------------------------------------------
def test_arg_defaults():
    a = jarvis.parse_args([])
    assert a.brain == "hub" and a.tts == "auto" and a.mode == "auto"
    assert a.stt_device == "auto"


def test_non_hub_brain_clears_the_hub_url():
    a = jarvis.parse_args(["--brain", "local"])
    assert a.hub == ""


# -- wake word -------------------------------------------------------------
def test_wake_word_defaults_to_jarvis():
    assert jarvis.parse_args([]).wake_word == "jarvis"


def test_wake_variants_cover_mishearings_and_can_be_disabled():
    assert "zarvis" in jarvis.wake_variants("Jarvis")
    assert jarvis.wake_variants("computer") == ("computer",)
    assert jarvis.wake_variants("") == ()


@pytest.mark.parametrize("said, command", [
    ("Jarvis, what time is it?", "what time is it?"),
    ("jarvis lock the tower", "lock the tower"),
    ("Hey Zarvis. New chat.", "New chat."),
    ("Jarvis", ""),
    # Whisper inserts a filler word rather than admit it heard an unknown
    # name. Observed live: "hey jarvis" came back as "Hey, it's Arvish."
    ("Hey, it's Arvish.", ""),
    ("Hey, it's Arvish. What time is it?", "What time is it?"),
    ("Arvis, lock the tower", "lock the tower"),
])
def test_wake_word_is_stripped_from_the_command(said, command):
    variants = jarvis.wake_variants("jarvis")
    assert jarvis.strip_wake_word(said, variants) == command


@pytest.mark.parametrize("said", [
    "what time is it?",                    # never addressed to me
    "so I said jarvis is the name",        # wake word, but not at the start
    "",
])
def test_speech_without_a_leading_wake_word_is_ignored(said):
    variants = jarvis.wake_variants("jarvis")
    assert jarvis.strip_wake_word(said, variants) is None


# -- language / greek ------------------------------------------------------
def test_english_prompt_is_unchanged():
    """No hint for English, so the default path stays exactly as it was."""
    assert jarvis.system_prompt_for("en") == jarvis.VOICE_SYSTEM_PROMPT


def test_greek_prompt_tells_the_model_to_answer_in_greek():
    """Whisper transcribing Greek does not make the model reply in Greek."""
    prompt = jarvis.system_prompt_for("el")
    assert "Greek" in prompt
    assert prompt.startswith(jarvis.VOICE_SYSTEM_PROMPT)


def test_auto_prompt_asks_it_to_mirror_the_language():
    assert "same language" in jarvis.system_prompt_for("auto")


def test_wake_word_follows_the_language():
    assert jarvis.parse_args([]).wake_word == "jarvis"
    assert jarvis.parse_args(["--language", "el"]).wake_word == "τζάρβις"


def test_an_explicit_wake_word_still_wins_over_the_language():
    args = jarvis.parse_args(["--language", "el", "--wake-word", "computer"])
    assert args.wake_word == "computer"


def test_empty_wake_word_survives_the_language_default():
    """'' means answer everything, and must not be replaced by a default."""
    assert jarvis.parse_args(["--wake-word", ""]).wake_word == ""


@pytest.mark.parametrize("said, command", [
    ("Τζάρβις, τι ώρα είναι;", "τι ώρα είναι;"),
    ("Γεια τζάρβις, κλείσε το φως", "κλείσε το φως"),
    ("τζάρβι", ""),
    ("Ε τζάρβις, τι ώρα είναι;", "τι ώρα είναι;"),
    ("Έι τζάρβις", ""),
    ("Γεια σου τζάρβις, κλείσε το φως", "κλείσε το φως"),
])
def test_greek_wake_word_is_stripped(said, command):
    variants = jarvis.wake_variants("τζάρβις")
    assert jarvis.strip_wake_word(said, variants) == command


@pytest.mark.parametrize("said, command", [
    # Every one of these is a real transcript from the live log, where
    # "Ε τζάρβις" came back merged into a single respelled word.
    ("Ετζάρβεις!", ""),
    ("Ετζάρβεις τι ώρα είναι;", "τι ώρα είναι;"),
    ("Έτζαρβις, κλείσε το φως", "κλείσε το φως"),
    ("ετζαρβις", ""),
])
def test_merged_greek_wake_word_is_recognised(said, command):
    variants = jarvis.wake_variants("τζάρβις")
    assert jarvis.strip_wake_word(said, variants) == command


def test_accents_do_not_decide_whether_it_wakes():
    variants = jarvis.wake_variants("τζάρβις")
    for spelling in ("Τζάρβις", "τζαρβις", "ΤΖΆΡΒΙΣ", "τζάρβις"):
        assert jarvis.strip_wake_word(f"{spelling} γεια", variants) == "γεια"


def test_unrelated_greek_speech_is_still_ignored():
    """Fuzzy matching must not turn every sentence into a command."""
    variants = jarvis.wake_variants("τζάρβις")
    for said in ("Καλημέρα τι κάνεις σήμερα;",
                 "Πάμε για καφέ αργότερα",
                 "Το φαγητό είναι έτοιμο"):
        assert jarvis.strip_wake_word(said, variants) is None


def test_fuzzy_matching_does_not_break_english():
    variants = jarvis.wake_variants("jarvis")
    assert jarvis.strip_wake_word("what time is it?", variants) is None
    assert jarvis.strip_wake_word("jarvis lock it", variants) == "lock it"


def test_greek_uses_a_greek_voice_and_english_a_british_one():
    assert voice_mod.SAY_VOICE_BY_LANGUAGE["el"] == "Melina"
    assert voice_mod.SAY_VOICE_BY_LANGUAGE["en"] == "Daniel"


def test_say_voice_switches_per_utterance(monkeypatch):
    """--language auto changes language turn by turn; the voice must follow."""
    monkeypatch.setattr(voice_mod.shutil, "which", lambda _n: "/usr/bin/say")
    v = voice_mod.SayVoice(voice="Daniel",
                           by_language=voice_mod.SAY_VOICE_BY_LANGUAGE)
    assert v.voice_for("el") == "Melina"
    assert v.voice_for("en") == "Daniel"
    assert v.voice_for(None) == "Daniel"           # unknown falls back
    assert v.voice_for("fr") == "Daniel"


def test_greek_falls_back_off_the_english_acoustic_gate(capsys):
    """Measured: "Έι τζάρβις" scores 0.069 against hey_jarvis, English 0.712.

    Leaving the gate on for Greek means it never wakes at all, which reads to
    the user as completely broken rather than as a missing model.
    """
    assert jarvis.build_gate(jarvis.parse_args(["--language", "el"])) is None
    assert "no acoustic wake model" in capsys.readouterr().out


def test_an_explicit_wake_model_is_still_honoured_for_greek(monkeypatch):
    """A custom-trained Greek .onnx must not be silently ignored."""
    import builtins

    real_import = builtins.__import__
    seen = {}

    class FakeWakeWord:
        def __init__(self, model=None, threshold=None):
            seen["model"] = model

    def fake_import(name, *a, **k):
        if name == "wakeword":
            return types.SimpleNamespace(WakeWord=FakeWakeWord)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    jarvis.build_gate(jarvis.parse_args(
        ["--language", "el", "--wake-model", "/tmp/el_jarvis.onnx"]))
    assert seen["model"] == "/tmp/el_jarvis.onnx"


def test_kokoro_is_refused_for_greek():
    """Kokoro has English voices only; failing loudly beats reading Greek
    aloud in an English voice."""
    args = jarvis.parse_args(["--language", "el", "--tts", "kokoro"])
    with pytest.raises(RuntimeError, match="no 'el' voice"):
        voice_mod.build_voice(args, plat="macos")


# -- local claude brain ----------------------------------------------------
def make_local_brain(dirs=None):
    brain = jarvis.LocalClaudeBrain.__new__(jarvis.LocalClaudeBrain)
    brain.session_id = None
    brain.model = None
    brain.timeout = 5
    brain.dirs = dirs or []
    brain.system_prompt = jarvis.VOICE_SYSTEM_PROMPT
    return brain


def test_brain_dirs_become_add_dir_flags(tmp_path):
    """Without --add-dir the brain can only read the folder it started in."""
    brain = make_local_brain(dirs=[str(tmp_path)])
    cmd = brain._command("what is in my notes")
    assert "--add-dir" in cmd
    assert cmd[cmd.index("--add-dir") + 1] == str(tmp_path)


def test_brain_dir_defaults_to_home():
    args = jarvis.parse_args([])
    assert args.brain_dir == [os.path.expanduser("~")]


def test_nonexistent_brain_dirs_are_dropped(monkeypatch, tmp_path):
    """A stale path would make every single turn fail at the CLI."""
    monkeypatch.setattr(jarvis.shutil, "which", lambda _n: "/usr/bin/claude")
    brain = jarvis.LocalClaudeBrain(
        dirs=[str(tmp_path), "/definitely/not/here"])
    assert brain.dirs == [str(tmp_path)]


def test_claude_parse_result_and_session():
    brain = make_local_brain()
    assert brain._parse(json.dumps(
        {"type": "result", "result": "Server is up.", "session_id": "abc-123",
         "is_error": False})) == "Server is up."
    assert brain.session_id == "abc-123"


def test_claude_parse_stream_json_list():
    brain = make_local_brain()
    out = brain._parse(json.dumps([
        {"type": "assistant", "message": {"content": "thinking"}},
        {"type": "result", "result": "Two emails.", "session_id": "s9"}]))
    assert out == "Two emails." and brain.session_id == "s9"


def test_claude_parse_plain_text():
    assert make_local_brain()._parse("just text") == "just text"


def test_claude_parse_error_raises():
    with pytest.raises(RuntimeError, match="rate limited"):
        make_local_brain()._parse(
            json.dumps({"is_error": True, "result": "rate limited"}))


def test_claude_command_includes_resume_and_voice_prompt():
    brain = make_local_brain()
    brain.session_id = "sid-1"
    brain.model = "sonnet"
    cmd = brain._command("hello")
    assert cmd[:3] == ["claude", "-p", "hello"]
    assert cmd[cmd.index("--resume") + 1] == "sid-1"
    assert cmd[cmd.index("--model") + 1] == "sonnet"
    assert jarvis.VOICE_SYSTEM_PROMPT in cmd


def test_claude_ask_end_to_end(monkeypatch):
    brain = make_local_brain()
    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        return types.SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
            {"result": "All good.", "session_id": "z1"}))

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert brain.ask("status?") == "All good."
    assert brain.session_id == "z1" and captured["cmd"][2] == "status?"


def test_claude_ask_nonzero_exit(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(
        returncode=1, stdout="", stderr="not logged in"))
    with pytest.raises(RuntimeError, match="not logged in"):
        make_local_brain().ask("hi")


# -- hub brain -------------------------------------------------------------
def test_hub_brain_posts_device_and_text(monkeypatch):
    seen = {}

    def fake_call(hub, path, payload=None, **kw):
        seen.update({"hub": hub, "path": path, "payload": payload})
        return {"ok": True, "reply": "Nine degrees."}

    monkeypatch.setattr(jarvis.protocol, "call", fake_call)
    brain = jarvis.HubBrain("http://hub:8765", "giorgoss-air")
    assert brain.ask("weather?") == "Nine degrees."
    assert seen["path"] == "/ask"
    assert seen["payload"] == {"device": "giorgoss-air", "text": "weather?"}


def test_hub_brain_raises_on_not_ok(monkeypatch):
    monkeypatch.setattr(jarvis.protocol, "call", lambda *a, **k: {
        "ok": False, "reply": "The model call failed."})
    with pytest.raises(RuntimeError, match="model call failed"):
        jarvis.HubBrain("http://hub:8765", "air").ask("hi")


# -- ollama brain ----------------------------------------------------------
def fake_ollama(monkeypatch, content):
    import urllib.request

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"message": {"content": content}}).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: FakeResp())


def test_ollama_history_grows_and_resets(monkeypatch):
    brain = jarvis.OllamaBrain(model="m")
    fake_ollama(monkeypatch, "Local reply.")
    assert brain.ask("hello") == "Local reply."
    assert [m["role"] for m in brain.history] == ["user", "assistant"]
    brain.reset()
    assert brain.history == []


def test_ollama_empty_reply_does_not_pollute_history(monkeypatch):
    brain = jarvis.OllamaBrain(model="m")
    fake_ollama(monkeypatch, "   ")
    with pytest.raises(RuntimeError):
        brain.ask("hello")
    assert brain.history == []


# -- speech-to-text backend selection --------------------------------------
def test_detect_backend_forced_cpu():
    assert jarvis.detect_backend("cpu") == ("cpu", "int8")


def test_detect_backend_uses_cuda_when_present(monkeypatch):
    monkeypatch.setitem(sys.modules, "ctranslate2",
                        types.SimpleNamespace(get_cuda_device_count=lambda: 1))
    device, compute = jarvis.detect_backend("auto")
    # int8_float32, not fp16: Pascal cards are poor at half precision
    assert (device, compute) == ("cuda", "int8_float32")


def test_detect_backend_falls_back_when_cuda_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "ctranslate2",
                        types.SimpleNamespace(get_cuda_device_count=lambda: 0))
    assert jarvis.detect_backend("auto") == ("cpu", "int8")


def test_detect_backend_survives_a_broken_ctranslate2(monkeypatch):
    def boom():
        raise OSError("no cuda runtime")

    monkeypatch.setitem(sys.modules, "ctranslate2",
                        types.SimpleNamespace(get_cuda_device_count=boom))
    assert jarvis.detect_backend("auto") == ("cpu", "int8")


# -- text-to-speech selection ---------------------------------------------
def test_tts_auto_falls_back_to_the_platform_voice(monkeypatch):
    args = jarvis.parse_args(["--kokoro-model", "/nope/m.onnx",
                              "--kokoro-voices", "/nope/v.bin"])
    monkeypatch.setattr(voice_mod.shutil, "which", lambda name: "/usr/bin/say")
    assert voice_mod.build_voice(args, plat="macos").name == "say"


def test_tts_auto_picks_sapi_on_windows(monkeypatch):
    args = jarvis.parse_args(["--kokoro-model", "/nope/m.onnx",
                              "--kokoro-voices", "/nope/v.bin"])
    monkeypatch.setattr(voice_mod.shutil, "which",
                        lambda name: "C:/powershell.exe")
    assert voice_mod.build_voice(args, plat="windows").name == "sapi"


def test_tts_kokoro_explicit_raises_when_missing():
    args = jarvis.parse_args(["--tts", "kokoro", "--kokoro-model", "/nope/m.onnx",
                              "--kokoro-voices", "/nope/v.bin"])
    with pytest.raises(RuntimeError, match="missing"):
        voice_mod.build_voice(args, plat="macos")


def test_tts_none():
    assert voice_mod.build_voice(jarvis.parse_args(["--tts", "none"])) is None


def test_voice_playback_is_serialised():
    """Two threads speaking must not overlap in the audio device."""
    import threading

    order = []

    class Slow(voice_mod.Voice):
        def _speak(self, text, lang=None):
            order.append(f"start {text}")
            import time
            time.sleep(0.05)
            order.append(f"end {text}")

    v = Slow()
    threads = [threading.Thread(target=v.speak, args=(str(i),)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i in range(0, 6, 2):
        assert order[i].startswith("start") and order[i + 1].startswith("end")


def test_empty_text_is_not_spoken():
    class Recorder(voice_mod.Voice):
        def __init__(self):
            super().__init__()
            self.said = []

        def _speak(self, text, lang=None):
            self.said.append(text)

    v = Recorder()
    v.speak("")
    v.speak("   ")
    v.speak("real")
    assert v.said == ["real"]


# -- shell escaping --------------------------------------------------------
def test_powershell_escaping_neutralises_quote_breakout():
    hostile = "hi'; Remove-Item C:\\ -Recurse; '"
    escaped = capabilities.escape_powershell(hostile)
    assert "';" not in escaped.replace("'';", "")
    assert escaped.count("''") >= 2


def test_powershell_escaping_handles_backticks_and_newlines():
    assert capabilities.escape_powershell("a`b\nc") == "a``b c"


def test_applescript_escaping_neutralises_quote_breakout():
    hostile = 'hi" & (do shell script "rm -rf ~") & "'
    escaped = capabilities.escape_applescript(hostile)
    assert '"' not in escaped.replace('\\"', "")


# -- capabilities allowlist ------------------------------------------------
def test_unknown_action_is_refused_and_lists_options():
    ok, out = capabilities.Capabilities(plat="linux").run("rm -rf /")
    assert ok is False and "unknown action" in out and "status" in out


def test_action_needing_an_argument_is_refused_without_one():
    ok, out = capabilities.Capabilities(plat="linux").run("notify", "")
    assert ok is False and "needs an argument" in out


def test_shell_action_is_absent_unless_enabled():
    assert "shell" not in capabilities.Capabilities(plat="linux").names()


def test_shell_action_rejects_anything_off_the_allowlist():
    caps = capabilities.Capabilities(plat="linux", allow_shell=True,
                                     shell_allowlist=["docker ps"])
    ok, out = caps.run("shell", "rm -rf /")
    assert ok is False or "not in the shell allowlist" in out


def test_say_action_uses_the_injected_voice():
    said = []
    caps = capabilities.Capabilities(plat="linux", speak=said.append)
    ok, out = caps.run("say", "hello there")
    assert ok is True and said == ["hello there"] and "spoke" in out


def test_say_without_a_voice_says_so():
    ok, out = capabilities.Capabilities(plat="linux").run("say", "hi")
    assert ok is True and "no voice" in out


def test_describe_is_json_serialisable_for_registration():
    caps = capabilities.Capabilities(plat="macos")
    payload = caps.describe()
    assert json.loads(json.dumps(payload)) == payload
    assert {"battery", "volume", "status"} <= set(caps.names())


def test_windows_registry_has_gpu_and_volume():
    assert {"gpu", "volume"} <= set(capabilities.Capabilities(
        plat="windows").names())


def test_volume_level_parsing():
    parse = capabilities.Capabilities._parse_level
    assert parse("40") == 40 and parse("set it to 200") == 100
    with pytest.raises(RuntimeError):
        parse("loud")


# -- audio -----------------------------------------------------------------
def test_write_wav_roundtrip(tmp_path):
    import wave

    import numpy as np

    path = tmp_path / "a.wav"
    audio = (np.sin(np.linspace(0, 40, 8000)) * 0.5).astype("float32")
    jarvis.write_wav(str(path), audio)
    with wave.open(str(path)) as wf:
        assert wf.getframerate() == jarvis.SAMPLE_RATE
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2
        assert wf.getnframes() == 8000


def test_rms_math():
    import numpy as np

    assert jarvis.Microphone._rms(np.zeros(100, dtype="float32")) == 0.0
    assert abs(jarvis.Microphone._rms(
        np.ones(100, dtype="float32")) - 1.0) < 1e-6


# -- HubAgent / threading.Thread collisions --------------------------------
def test_hub_agent_does_not_shadow_thread_internals():
    """Python 3.13 added `Thread._handle`, which silently ate our method.

    The symptom was brutal and remote: the first job dispatched to a device
    raised `'_thread._ThreadHandle' object is not callable`, killed the
    worker thread, and left the device registered but permanently deaf.
    Any name Thread uses is unsafe for us to define.
    """
    import threading

    probe = threading.Thread()
    reserved = set(dir(probe)) | set(vars(probe))
    ours = {name for name in vars(jarvis.HubAgent)
            if not name.startswith("__")}
    # `run` is the documented override; everything else must be ours alone.
    assert ours & reserved <= {"run"}, (
        f"HubAgent members shadowed by threading.Thread: "
        f"{sorted(ours & reserved - {'run'})}")


def test_hub_agent_is_really_a_daemon_thread():
    """`daemon = True` as a class attribute only shadows Thread's property.

    The getter then lies: `agent.daemon` is True while `_daemonic` stays
    False, so the interpreter blocks on the thread at exit.
    """
    agent = jarvis.HubAgent("http://127.0.0.1:1", "probe",
                            capabilities.Capabilities(),
                            on_speech=lambda t: None)
    assert agent.daemon is True
    assert agent._daemonic is True, "thread is not actually a daemon"


def test_a_failing_job_does_not_kill_the_worker(monkeypatch):
    """One bad job must be logged and stepped over, not fatal."""
    agent = jarvis.HubAgent("http://127.0.0.1:1", "probe",
                            capabilities.Capabilities(),
                            on_speech=lambda t: None)
    calls = []

    def boom(job):
        calls.append(job)
        raise RuntimeError("job exploded")

    monkeypatch.setattr(agent, "_run_job", boom)
    # the speech loop shares protocol.call; silence it so it cannot win the
    # race to set stop_event before the worker has run a single pass
    monkeypatch.setattr(agent, "_speech_loop", lambda: None)
    agent.connected = True
    agent._last_register = jarvis.time.monotonic()

    def serve_one_batch(*_a, **_k):
        """Hand over two jobs, then end the loop."""
        agent.stop_event.set()
        return {"jobs": [{"id": "1"}, {"id": "2"}]}

    monkeypatch.setattr(jarvis.protocol, "call", serve_one_batch)
    agent.run()
    assert len(calls) == 2, "worker abandoned the batch after the first failure"


# -- acoustic wake word ----------------------------------------------------
class _FakeOwwModel:
    """Stands in for openwakeword.model.Model, recording what it was fed."""

    def __init__(self, wakeword_models=None, inference_framework=None):
        self.models = {"hey_jarvis": object()}
        self.chunks: list[int] = []
        self.resets = 0
        self.score = 0.0

    def predict(self, chunk):
        self.chunks.append(len(chunk))
        return {"hey_jarvis": self.score}

    def reset(self):
        self.resets += 1


@pytest.fixture
def fake_oww(monkeypatch):
    """Install a fake openwakeword so these run without the real package."""
    mod = types.ModuleType("openwakeword.model")
    mod.Model = _FakeOwwModel
    pkg = types.ModuleType("openwakeword")
    pkg.model = mod
    monkeypatch.setitem(sys.modules, "openwakeword", pkg)
    monkeypatch.setitem(sys.modules, "openwakeword.model", mod)
    import wakeword

    return wakeword


def test_wake_word_feeds_the_model_its_required_chunk_size(fake_oww):
    """The mic speaks in 30ms blocks; the model only accepts 80ms ones."""
    import numpy as np

    ww = fake_oww.WakeWord()
    for _ in range(8):                                 # 8 x 480 = 3840
        ww.feed(np.zeros(480, dtype="float32"))
    assert ww.model.chunks, "model was never called"
    assert set(ww.model.chunks) == {fake_oww.CHUNK_SAMPLES}


def test_wake_word_carries_the_remainder_instead_of_dropping_it(fake_oww):
    """Dropping the leftover would punch holes in the phrase every block."""
    import numpy as np

    ww = fake_oww.WakeWord()
    total = 0
    for _ in range(10):
        ww.feed(np.full(480, 0.5, dtype="float32"))
        total += 480
    consumed = sum(ww.model.chunks)
    assert consumed + ww._tail.size == total, "audio went missing"
    assert ww._tail.size < fake_oww.CHUNK_SAMPLES


def test_wake_word_triggers_on_threshold(fake_oww):
    import numpy as np

    ww = fake_oww.WakeWord(threshold=0.5)
    ww.model.score = 0.9
    assert ww.triggered(np.zeros(1280, dtype="float32")) is True
    ww.model.score = 0.1
    assert ww.triggered(np.zeros(1280, dtype="float32")) is False


def test_wake_word_reset_clears_the_carry_buffer(fake_oww):
    import numpy as np

    ww = fake_oww.WakeWord()
    ww.feed(np.zeros(480, dtype="float32"))
    assert ww._tail.size > 0
    ww.reset()
    assert ww._tail.size == 0 and ww.model.resets == 1


def test_auto_falls_back_when_openwakeword_is_missing(monkeypatch, capsys):
    """A missing optional dep costs the gate, never the assistant."""
    import builtins

    real_import = builtins.__import__

    def no_wakeword(name, *a, **k):
        if name == "wakeword":
            raise ImportError("no module named wakeword")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_wakeword)
    args = jarvis.parse_args([])
    assert args.wake_model == "auto"
    assert jarvis.build_gate(args) is None
    assert "falling back" in capsys.readouterr().out


def test_an_explicitly_named_model_is_not_silently_skipped(monkeypatch):
    """If the user asked for a specific model, failing quietly hides it."""
    import builtins

    real_import = builtins.__import__

    def no_wakeword(name, *a, **k):
        if name == "wakeword":
            raise ImportError("boom")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_wakeword)
    args = jarvis.parse_args(["--wake-model", "hey_mycroft"])
    with pytest.raises(ImportError):
        jarvis.build_gate(args)


def test_wake_model_none_disables_the_gate():
    assert jarvis.build_gate(jarvis.parse_args(["--wake-model", "none"])) is None


# -- follow-up window ------------------------------------------------------
def _silent_mic():
    """A Microphone with no stream - we drive its queue by hand."""
    return jarvis.Microphone()


def _feed(mic, blocks, delay=0.02):
    """Push blocks in from a thread.

    wait_for_speech() drains the queue on entry, so anything queued up front
    is discarded before it ever looks - the audio has to arrive after.
    """
    import threading

    def pump():
        time.sleep(delay)
        for block in blocks:
            mic._q.put(block)

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    return t


def test_follow_up_window_gives_up_on_silence():
    """A silent window must end, or the wake phrase never comes back."""
    import numpy as np

    mic = _silent_mic()
    mic.threshold = 0.01
    _feed(mic, [np.zeros((480, 1), dtype="float32")] * 20)
    started = time.monotonic()
    assert mic.wait_for_speech(timeout=0.4) is None
    assert time.monotonic() - started < 3.0, "timeout did not fire"


def test_follow_up_window_returns_pre_roll_when_someone_talks():
    import numpy as np

    mic = _silent_mic()
    mic.threshold = 0.01
    _feed(mic, [np.full((480, 1), 0.5, dtype="float32")] * 8)
    priming = mic.wait_for_speech(timeout=5.0)
    assert priming is not None and len(priming) > 0


def test_wait_for_speech_without_a_timeout_still_blocks_for_speech():
    """The no-timeout path is what the non-gate mode uses; keep it working."""
    import numpy as np

    mic = _silent_mic()
    mic.threshold = 0.01
    quiet = [np.zeros((480, 1), dtype="float32")] * 4
    loud = [np.full((480, 1), 0.5, dtype="float32")] * 8
    _feed(mic, quiet + loud)
    assert mic.wait_for_speech() is not None


def test_calibrating_in_a_loud_moment_cannot_leave_it_deaf():
    """The bug: calibrate while the machine is speaking its own reply.

    noise floor 0.4454 x 4 gave a threshold of 1.7816. RMS cannot exceed 1.0,
    so no human voice could ever cross it and the client went silently deaf -
    it woke on the phrase, then caught "nothing" forever.
    """
    import numpy as np

    mic = jarvis.Microphone(max_level=0.12)
    loud = np.full((480, 1), 0.45, dtype="float32")
    for _ in range(40):
        mic._q.put(loud)
    mic.calibrate(0.2)
    assert mic.threshold <= 0.12
    assert mic.threshold < 1.0, "threshold above full scale is always deaf"


def test_a_quiet_calibration_still_respects_the_floor():
    import numpy as np

    mic = jarvis.Microphone(min_level=0.01, max_level=0.12)
    for _ in range(40):
        mic._q.put(np.zeros((480, 1), dtype="float32"))
    mic.calibrate(0.2)
    assert mic.threshold == 0.01


def test_follow_up_defaults_on_and_can_be_switched_off():
    assert jarvis.parse_args([]).follow_up == 8.0
    assert jarvis.parse_args(["--follow-up", "0"]).follow_up == 0.0


if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", __file__]))
