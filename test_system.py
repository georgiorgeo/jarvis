"""End-to-end: a real hub process, a stubbed `claude`, two real device agents.

This exercises the whole cross-device path — hub HTTP, auth, the generated
`jarvis-device` shim, PATH injection into the brain subprocess, job dispatch,
long-poll pickup, capability execution and the reply coming back.
"""

import json
import os
import platform
import socket
import subprocess
import sys
import textwrap
import threading
import time

import pytest

import protocol
from capabilities import Capabilities
from jarvis import HubAgent

HERE = os.path.dirname(os.path.abspath(__file__))
TOKEN = "test-token-abc123"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


FAKE_CLAUDE = textwrap.dedent('''
    #!/usr/bin/env python3
    """Stand-in for the real claude CLI, so tests never call the network."""
    import json, os, subprocess, sys

    argv = sys.argv[1:]
    with open(os.environ["FAKE_CLAUDE_LOG"], "a") as fh:
        fh.write(json.dumps(argv) + "\\n")

    prompt = ""
    for i, a in enumerate(argv):
        if a == "-p" and i + 1 < len(argv):
            prompt = argv[i + 1]

    reply = "I heard you."
    if "roster" in prompt:
        out = subprocess.run(["jarvis-device", "list"],
                             capture_output=True, text=True)
        reply = "Devices: " + out.stdout.replace("\\n", " | ")
    elif "desktop status" in prompt:
        out = subprocess.run(["jarvis-device", "run", "tower", "status"],
                             capture_output=True, text=True)
        reply = "Desktop says: " + out.stdout.strip()
    elif "bad action" in prompt:
        out = subprocess.run(["jarvis-device", "run", "tower", "selfdestruct"],
                             capture_output=True, text=True)
        reply = "Result: " + out.stdout.strip()
    elif "tell the desktop" in prompt:
        out = subprocess.run(["jarvis-device", "say", "tower", "dinner is ready"],
                             capture_output=True, text=True)
        reply = "Relayed: " + out.stdout.strip()
    elif "wake the desktop" in prompt:
        out = subprocess.run(["jarvis-device", "wake", "tower"],
                             capture_output=True, text=True)
        reply = "Wake: " + out.stdout.strip()

    print(json.dumps({"type": "result", "result": reply,
                      "session_id": "fake-session-1", "is_error": False}))
''').lstrip()


@pytest.fixture(scope="module")
def hub_server(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hub")
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(FAKE_CLAUDE)
    fake.chmod(0o755)
    log = tmp / "claude-calls.log"

    port = free_port()
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["JARVIS_TOKEN"] = TOKEN
    env["FAKE_CLAUDE_LOG"] = str(log)

    proc = subprocess.Popen(
        [sys.executable, os.path.join(HERE, "hub.py"),
         "--bind", "127.0.0.1", "--port", str(port),
         "--state-dir", str(tmp / "state"),
         "--mac", "tower=AA:BB:CC:DD:EE:FF"],
        env=env, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True)

    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError(f"hub died:\n{proc.stdout.read()}")
        try:
            protocol.call(url, "/health", timeout=1)
            break
        except protocol.HubError:
            time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError("hub never came up")

    os.environ["JARVIS_TOKEN"] = TOKEN
    yield {"url": url, "log": log, "proc": proc}

    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture(scope="module")
def devices(hub_server):
    """Two real HubAgents: the laptop and the desktop."""
    url = hub_server["url"]
    spoken = {"air": [], "tower": []}
    agents = {}
    for name, key in (("giorgoss-air", "air"), ("tower", "tower")):
        caps = Capabilities(speak=lambda t, k=key: spoken[k].append(t))
        agent = HubAgent(url, name, caps, on_speech=lambda t, k=key:
                         spoken[k].append(t))
        assert agent.register_once(), f"{name} could not register"
        agent.start()
        agents[key] = agent
    time.sleep(0.6)                       # let the long-polls attach
    yield {"agents": agents, "spoken": spoken, "url": url}
    for agent in agents.values():
        agent.stop()


def ask(url, device, text, timeout=60):
    return protocol.call(url, "/ask", {"device": device, "text": text},
                         timeout=timeout)


# -- registration ----------------------------------------------------------
def test_both_devices_register_and_report_online(devices):
    data = protocol.call(devices["url"], "/devices", timeout=10)
    names = {d["name"]: d for d in data["devices"]}
    assert set(names) == {"giorgoss-air", "tower"}
    assert all(d["online"] for d in names.values())
    assert "status" in [a["name"] for a in names["tower"]["actions"]]


def test_mac_from_hub_flag_reaches_the_device_record(devices):
    data = protocol.call(devices["url"], "/devices", timeout=10)
    tower = next(d for d in data["devices"] if d["name"] == "tower")
    assert tower["can_wake"] is True


# -- auth ------------------------------------------------------------------
def test_requests_without_token_are_rejected(devices):
    with pytest.raises(protocol.HubError) as exc:
        protocol.call(devices["url"], "/devices", timeout=10, auth="wrong")
    assert "401" in str(exc.value)


def test_health_needs_no_token(devices):
    assert protocol.call(devices["url"], "/health", timeout=10,
                         auth="wrong")["ok"] is True


# -- direct dispatch -------------------------------------------------------
def test_dispatch_status_to_the_other_machine(devices):
    result = protocol.call(devices["url"], "/dispatch",
                           {"target": "tower", "action": "status",
                            "timeout": 20}, timeout=30)
    assert result["ok"] is True
    # both agents run on this machine, so the OS is whatever we're on now -
    # asserting a specific one only ever passed on the author's Linux box
    assert "host" in result["output"]
    assert f"os {platform.system()}" in result["output"]


def test_dispatch_rejects_an_action_that_does_not_exist(devices):
    result = protocol.call(devices["url"], "/dispatch",
                           {"target": "tower", "action": "rm -rf /",
                            "timeout": 20}, timeout=30)
    assert result["ok"] is False
    assert "unknown action" in result["output"]
    assert "available:" in result["output"]


def test_dispatch_to_unknown_device(devices):
    result = protocol.call(devices["url"], "/dispatch",
                           {"target": "toaster", "action": "status"},
                           timeout=15)
    assert result["ok"] is False and "no device called" in result["output"]


def test_speech_push_reaches_the_target_device(devices):
    devices["spoken"]["tower"].clear()
    result = protocol.call(devices["url"], "/speak",
                           {"target": "tower", "text": "hello over there"},
                           timeout=15)
    assert result["ok"] is True
    for _ in range(60):
        if "hello over there" in devices["spoken"]["tower"]:
            break
        time.sleep(0.1)
    assert "hello over there" in devices["spoken"]["tower"]


# -- through the brain -----------------------------------------------------
def test_brain_can_list_devices(devices):
    reply = ask(devices["url"], "giorgoss-air", "give me the roster")["reply"]
    assert "giorgoss-air" in reply and "tower" in reply
    assert "the user is speaking from here" in reply


def test_brain_reads_status_off_the_other_machine(devices):
    data = ask(devices["url"], "giorgoss-air", "what is the desktop status")
    assert data["ok"] is True
    assert "Desktop says:" in data["reply"]
    assert f"os {platform.system()}" in data["reply"]


def test_brain_cannot_invent_an_action(devices):
    reply = ask(devices["url"], "giorgoss-air", "try a bad action")["reply"]
    assert "FAILED" in reply and "unknown action" in reply


def test_brain_can_speak_on_the_other_machine(devices):
    devices["spoken"]["tower"].clear()
    reply = ask(devices["url"], "giorgoss-air", "tell the desktop something")["reply"]
    assert "Spoken on tower" in reply
    for _ in range(60):
        if "dinner is ready" in devices["spoken"]["tower"]:
            break
        time.sleep(0.1)
    assert "dinner is ready" in devices["spoken"]["tower"]


def test_brain_wake_reports_already_awake(devices):
    reply = ask(devices["url"], "giorgoss-air", "wake the desktop")["reply"]
    assert "already awake" in reply


# -- brain invocation details ---------------------------------------------
def test_brain_is_called_with_a_locked_down_tool_allowlist(hub_server, devices):
    calls = [json.loads(line) for line in
             open(hub_server["log"]).read().splitlines() if line.strip()]
    assert calls, "fake claude was never invoked"
    last = calls[-1]
    assert "--allowed-tools" in last
    assert last[last.index("--allowed-tools") + 1] == "Bash(jarvis-device:*)"
    assert last[last.index("--permission-mode") + 1] == "default"
    assert "--max-turns" in last
    assert "bypassPermissions" not in " ".join(last)


def test_session_is_resumed_so_devices_share_one_conversation(hub_server, devices):
    ask(devices["url"], "giorgoss-air", "first thing")
    ask(devices["url"], "tower", "second thing from the other machine")
    calls = [json.loads(line) for line in
             open(hub_server["log"]).read().splitlines() if line.strip()]
    last = calls[-1]
    assert "--resume" in last
    assert last[last.index("--resume") + 1] == "fake-session-1"


def test_the_speaking_device_is_named_in_the_system_prompt(hub_server, devices):
    ask(devices["url"], "tower", "who am I")
    calls = [json.loads(line) for line in
             open(hub_server["log"]).read().splitlines() if line.strip()]
    prompt = calls[-1][calls[-1].index("--append-system-prompt") + 1]
    assert "speaking from the device named 'tower'" in prompt


def test_reset_clears_the_shared_session(hub_server, devices):
    protocol.call(devices["url"], "/reset", {}, timeout=10)
    ask(devices["url"], "giorgoss-air", "after the reset")
    calls = [json.loads(line) for line in
             open(hub_server["log"]).read().splitlines() if line.strip()]
    assert "--resume" not in calls[-1]


# -- resilience ------------------------------------------------------------
def test_client_survives_the_hub_going_away():
    """A HubBrain call against a dead hub raises a clean error, not a crash."""
    from jarvis import HubBrain

    brain = HubBrain(f"http://127.0.0.1:{free_port()}", "giorgoss-air",
                     timeout=3)
    with pytest.raises(protocol.HubError) as exc:
        brain.ask("anything")
    assert "cannot reach hub" in str(exc.value)


def test_agent_reports_disconnected_without_raising():
    caps = Capabilities()
    agent = HubAgent(f"http://127.0.0.1:{free_port()}", "ghost", caps,
                     on_speech=lambda t: None)
    assert agent.register_once() is False
    assert agent.connected is False


def test_concurrent_asks_do_not_interleave(devices):
    """The brain lock serialises turns from two devices."""
    results = {}

    def run(key, device):
        results[key] = ask(devices["url"], device, f"hello from {device}")

    threads = [threading.Thread(target=run, args=(i, d)) for i, d in
               enumerate(("giorgoss-air", "tower"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert len(results) == 2
    assert all(r["ok"] for r in results.values())


def test_client_reconnects_after_the_hub_restarts(tmp_path):
    """Kill the hub mid-long-poll: the agent must retry, not die."""
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env["JARVIS_TOKEN"] = TOKEN

    def start():
        p = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "hub.py"), "--bind", "127.0.0.1",
             "--port", str(port), "--state-dir", str(tmp_path / "state")],
            env=env, cwd=HERE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                protocol.call(url, "/health", timeout=1)
                return p
            except protocol.HubError:
                time.sleep(0.1)
        p.kill()
        raise RuntimeError("hub never came up")

    proc = start()
    agent = HubAgent(url, "flaky", Capabilities(), on_speech=lambda t: None)
    assert agent.register_once()
    agent.start()
    time.sleep(0.5)
    try:
        proc.terminate()
        proc.wait(timeout=5)
        time.sleep(1.0)
        assert agent.is_alive(), "agent thread died when the hub went away"
        proc = start()
        for _ in range(100):
            if agent.connected:
                break
            time.sleep(0.1)
        assert agent.connected, "agent never reconnected"
        result = protocol.call(url, "/dispatch",
                               {"target": "flaky", "action": "status",
                                "timeout": 20}, timeout=30)
        assert result["ok"] is True
    finally:
        agent.stop()
        proc.terminate()
        proc.wait(timeout=5)
