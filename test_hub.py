"""Unit tests for hub logic that needs no network."""

import json
import time

import capabilities
import hub as hub_mod


def make_hub(**over):
    argv = ["--state-dir", over.pop("state_dir", "/tmp/jarvis-test")]
    for key, value in over.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return hub_mod.Hub(hub_mod.parse_args(argv))


def register(h, name, platform_name, actions=("status",), mac=""):
    return h.register(name, platform_name,
                      [{"name": a, "help": "", "takes_arg": False}
                       for a in actions], mac)


# -- device resolution -----------------------------------------------------
def test_resolve_exact_and_case_insensitive():
    h = make_hub()
    register(h, "giorgoss-air", "macos")
    assert h.resolve("giorgoss-air").name == "giorgoss-air"
    assert h.resolve("GIORGOSS-AIR").name == "giorgoss-air"


def test_resolve_partial_name():
    h = make_hub()
    register(h, "giorgoss-air", "macos")
    register(h, "home-server", "linux")
    assert h.resolve("home").name == "home-server"


def test_resolve_by_spoken_alias():
    h = make_hub()
    register(h, "giorgoss-air", "macos")
    register(h, "tower", "windows")
    assert h.resolve("laptop").name == "giorgoss-air"
    assert h.resolve("desktop").name == "tower"
    assert h.resolve("pc").name == "tower"


def test_resolve_ambiguous_returns_none():
    h = make_hub()
    register(h, "pc-one", "windows")
    register(h, "pc-two", "windows")
    assert h.resolve("desktop") is None          # two windows boxes, ambiguous
    assert h.resolve("") is None
    assert h.resolve("nothing-like-this") is None


def test_offline_after_grace_period():
    h = make_hub()
    register(h, "tower", "windows")
    h.devices["tower"].last_seen = time.time() - 999
    assert h.devices["tower"].online is False
    result = h.dispatch("tower", "status")
    assert result["ok"] is False and "offline" in result["output"]


def test_dispatch_unknown_device_lists_known():
    h = make_hub()
    register(h, "tower", "windows")
    result = h.dispatch("toaster", "status")
    assert result["ok"] is False
    assert "tower" in result["output"]


def test_dispatch_times_out_when_nobody_polls():
    h = make_hub()
    register(h, "tower", "windows")
    started = time.monotonic()
    result = h.dispatch("tower", "status", timeout=0.4)
    assert result["ok"] is False
    assert "did not answer" in result["output"]
    assert time.monotonic() - started < 3
    assert not h.jobs                              # job cleaned up, no leak


def test_take_jobs_returns_queued_work():
    h = make_hub()
    register(h, "tower", "windows")
    import threading

    result = {}
    t = threading.Thread(target=lambda: result.update(
        h.dispatch("tower", "disk", timeout=5)))
    t.start()
    jobs = h.take_jobs("tower", wait=3)
    assert len(jobs) == 1 and jobs[0]["action"] == "disk"
    h.complete(jobs[0]["id"], True, "120 GB free")
    t.join(timeout=5)
    assert result["ok"] is True and result["output"] == "120 GB free"


def test_complete_unknown_job_is_rejected():
    h = make_hub()
    assert h.complete("nope", True, "x")["ok"] is False


def test_take_jobs_unknown_device_returns_empty_fast():
    h = make_hub()
    started = time.monotonic()
    assert h.take_jobs("ghost", wait=5) == []
    assert time.monotonic() - started < 1


# -- speech push -----------------------------------------------------------
def test_push_speech_to_online_device():
    h = make_hub()
    register(h, "tower", "windows")
    assert h.push_speech("desktop", "dinner is ready")["ok"] is True
    assert h.take_speech("tower", wait=1) == ["dinner is ready"]


def test_push_speech_to_offline_device_fails():
    h = make_hub()
    register(h, "tower", "windows")
    h.devices["tower"].last_seen = time.time() - 999
    assert h.push_speech("tower", "hello")["ok"] is False


# -- wake on lan -----------------------------------------------------------
def test_wake_without_mac_explains_how_to_fix():
    h = make_hub()
    register(h, "tower", "windows")
    result = h.wake("tower")
    assert result["ok"] is False and "--mac" in result["output"]


def test_wake_skips_when_already_awake():
    h = make_hub()
    register(h, "tower", "windows", mac="AA:BB:CC:DD:EE:FF")
    assert h.wake("tower") == {"ok": True, "output": "tower is already awake"}


def test_wake_sends_packet_when_offline():
    h = make_hub()
    register(h, "tower", "windows", mac="AA:BB:CC:DD:EE:FF")
    h.devices["tower"].last_seen = time.time() - 999
    result = h.wake("tower")
    assert result["ok"] is True and "magic packet" in result["output"]


def test_mac_from_command_line_is_applied_on_register():
    h = make_hub()
    h.macs = {"tower": "11:22:33:44:55:66"}
    register(h, "tower", "windows")
    assert h.devices["tower"].mac == "11:22:33:44:55:66"


def test_parse_mac_argument():
    assert hub_mod.parse_mac(["Tower=AA:BB:CC:DD:EE:FF"]) == {
        "tower": "AA:BB:CC:DD:EE:FF"}


def test_wake_on_lan_packet_shape(monkeypatch):
    sent = {}

    class FakeSocket:
        def setsockopt(self, *a):
            pass

        def sendto(self, data, addr):
            sent["data"] = data
            sent["addr"] = addr

        def close(self):
            pass

    monkeypatch.setattr(capabilities.socket, "socket", lambda *a, **k: FakeSocket())
    capabilities.wake_on_lan("aa:bb:cc:dd:ee:ff", broadcast="192.168.2.255")
    assert sent["data"][:6] == b"\xff" * 6
    assert len(sent["data"]) == 102
    assert sent["data"][6:12] == bytes.fromhex("aabbccddeeff")
    assert sent["addr"] == ("192.168.2.255", 9)


def test_wake_on_lan_rejects_bad_mac():
    for bad in ("not-a-mac", "aa:bb:cc:dd:ee", "zz:bb:cc:dd:ee:ff"):
        try:
            capabilities.wake_on_lan(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad MAC {bad}")


# -- brain output parsing --------------------------------------------------
def test_parse_result_and_captures_session():
    h = make_hub()
    assert h._parse(json.dumps({"result": "Nine degrees.",
                                "session_id": "s1"})) == "Nine degrees."
    assert h.session_id == "s1"


def test_parse_stream_json_list():
    h = make_hub()
    out = h._parse(json.dumps([{"type": "assistant"},
                               {"type": "result", "result": "Done.",
                                "session_id": "s2"}]))
    assert out == "Done." and h.session_id == "s2"


def test_parse_error_flag_raises():
    h = make_hub()
    try:
        h._parse(json.dumps({"is_error": True, "result": "boom"}))
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_reset_clears_session():
    h = make_hub()
    h.session_id = "s3"
    h.reset()
    assert h.session_id is None


# -- system prompt ---------------------------------------------------------
def test_system_prompt_lists_devices_and_marks_speaker():
    h = make_hub()
    register(h, "giorgoss-air", "macos", actions=("status", "battery"))
    register(h, "tower", "windows", actions=("status", "gpu"),
             mac="AA:BB:CC:DD:EE:FF")
    prompt = h._system_prompt("giorgoss-air")
    assert "speaking from the device named 'giorgoss-air'" in prompt
    assert "giorgoss-air [macos, online]" in prompt
    assert "battery" in prompt and "gpu" in prompt
    assert "can be woken remotely" in prompt
    assert "jarvis-device" in prompt


def test_system_prompt_marks_offline_devices():
    h = make_hub()
    register(h, "tower", "windows")
    h.devices["tower"].last_seen = time.time() - 999
    assert "OFFLINE" in h._system_prompt("other")


def test_shim_is_executable_and_points_at_the_cli(tmp_path):
    h = make_hub(state_dir=str(tmp_path))
    import os

    path = os.path.join(h.shim_dir, "jarvis-device")
    assert os.path.exists(path) and os.access(path, os.X_OK)
    assert "jarvis_device.py" in open(path).read()
