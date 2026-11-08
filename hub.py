#!/usr/bin/env python3
"""jarvis hub - shared brain, device registry and cross-device command bus.

Runs on one always-on machine (your-server). Holds the single Claude
session, so a conversation started on the laptop continues on the desktop.
Clients stay thin: mic, speech-to-text, text-to-speech.

    python hub.py --bind 0.0.0.0 --port 8765

Security: every request needs the shared token in the X-Jarvis-Token header.
Binding to anything other than loopback without JARVIS_TOKEN set is refused.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import protocol
from capabilities import wake_on_lan

VOICE_SYSTEM_PROMPT = (
    "You are a spoken voice assistant. Your replies are read aloud by a "
    "text-to-speech engine, so: no markdown, no bullet points, no code blocks, "
    "no emoji, no URLs unless asked. Write plain sentences a person would say. "
    "Be brief - two to four sentences unless the user explicitly asks for a "
    "long report. If you do not know something, say so in one sentence."
)

DEVICE_PROMPT = (
    "\n\nYou can inspect and control the user's other machines with the "
    "`jarvis-device` command, which you run through Bash:\n"
    "  jarvis-device list                     - devices, whether they are "
    "online, and what each one can do\n"
    "  jarvis-device run <device> <action> [argument]  - perform an action\n"
    "  jarvis-device say <device> <message>   - speak a message aloud on "
    "another machine\n"
    "  jarvis-device wake <device>            - wake a sleeping machine over "
    "the network\n"
    "Run `jarvis-device list` first when you are unsure what exists. Actions "
    "are a fixed safe set per machine; there is no arbitrary shell access. "
    "The user is speaking from the device named below, so 'this machine' means "
    "that one and any other name means a remote machine. Report results in one "
    "or two spoken sentences - never read raw command output aloud verbatim, "
    "summarise it."
)


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------
class Device:
    def __init__(self, name: str, platform: str, capabilities: list[dict],
                 mac: str = "") -> None:
        self.name = name
        self.platform = platform
        self.capabilities = capabilities
        self.mac = mac
        self.last_seen = time.time()
        self.jobs: list[dict] = []
        self.speech: list[str] = []
        self.cond = threading.Condition()

    @property
    def online(self) -> bool:
        return (time.time() - self.last_seen) < protocol.ONLINE_GRACE_SECONDS

    def summary(self) -> dict:
        return {
            "name": self.name,
            "platform": self.platform,
            "online": self.online,
            "seconds_since_seen": round(time.time() - self.last_seen, 1),
            "actions": self.capabilities,
            "can_wake": bool(self.mac),
        }


class Hub:
    def __init__(self, args) -> None:
        self.args = args
        self.devices: dict[str, Device] = {}
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.brain_lock = threading.Lock()
        self.session_id: str | None = None
        self.macs: dict[str, str] = dict(args.mac or {})
        self.shim_dir = self._install_shim()

    # -- device registry ---------------------------------------------------
    def register(self, name: str, platform_name: str,
                 capabilities: list[dict], mac: str = "") -> dict:
        with self.lock:
            dev = self.devices.get(name)
            if dev is None:
                dev = Device(name, platform_name, capabilities, mac)
                self.devices[name] = dev
                print(f"[hub] + {name} ({platform_name}) "
                      f"{len(capabilities)} actions")
            else:
                dev.platform = platform_name
                dev.capabilities = capabilities
                if mac:
                    dev.mac = mac
            if not dev.mac and name in self.macs:
                dev.mac = self.macs[name]
            dev.last_seen = time.time()
        return {"ok": True, "heartbeat": protocol.HEARTBEAT_SECONDS,
                "protocol": protocol.PROTOCOL_VERSION}

    def roster(self) -> list[dict]:
        with self.lock:
            devices = list(self.devices.values())
        return [d.summary() for d in sorted(devices, key=lambda d: d.name)]

    def _get(self, name: str) -> Device | None:
        with self.lock:
            return self.devices.get(name)

    def resolve(self, name: str) -> Device | None:
        """Match a device name loosely - the brain may say 'desktop' or 'Mac'."""
        target = (name or "").strip().lower()
        if not target:
            return None
        with self.lock:
            devices = list(self.devices.values())
        for dev in devices:
            if dev.name.lower() == target:
                return dev
        matches = [d for d in devices
                   if target in d.name.lower() or d.name.lower() in target]
        if len(matches) == 1:
            return matches[0]
        aliases = {"mac": "macos", "macbook": "macos", "laptop": "macos",
                   "pc": "windows", "desktop": "windows",
                   "windows": "windows", "linux": "linux", "server": "linux"}
        want = aliases.get(target)
        if want:
            by_platform = [d for d in devices if d.platform == want]
            if len(by_platform) == 1:
                return by_platform[0]
        return None

    # -- command bus -------------------------------------------------------
    def dispatch(self, target: str, action: str, arg: str = "",
                 timeout: float = 30.0) -> dict:
        dev = self.resolve(target)
        if dev is None:
            known = ", ".join(d["name"] for d in self.roster()) or "none"
            return {"ok": False, "output": f"no device called '{target}'. "
                                           f"known devices: {known}"}
        if not dev.online:
            return {"ok": False,
                    "output": f"{dev.name} is offline (last seen "
                              f"{round(time.time() - dev.last_seen)}s ago). "
                              f"Try waking it first."}
        job = {"id": uuid.uuid4().hex[:12], "action": action, "arg": arg,
               "device": dev.name, "done": threading.Event(),
               "ok": False, "output": ""}
        with self.lock:
            self.jobs[job["id"]] = job
        with dev.cond:
            dev.jobs.append(job)
            dev.cond.notify_all()
        if not job["done"].wait(timeout):
            with self.lock:
                self.jobs.pop(job["id"], None)
            with dev.cond:
                if job in dev.jobs:
                    dev.jobs.remove(job)
            return {"ok": False,
                    "output": f"{dev.name} did not answer within {timeout:g}s"}
        with self.lock:
            self.jobs.pop(job["id"], None)
        return {"ok": job["ok"], "output": job["output"], "device": dev.name}

    def take_jobs(self, name: str, wait: float) -> list[dict]:
        dev = self._get(name)
        if dev is None:
            return []
        deadline = time.monotonic() + wait
        with dev.cond:
            while not dev.jobs:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                dev.cond.wait(remaining)
            taken = [{"id": j["id"], "action": j["action"], "arg": j["arg"]}
                     for j in dev.jobs]
            dev.jobs.clear()
        return taken

    def complete(self, job_id: str, ok: bool, output: str) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            return {"ok": False, "error": "unknown or expired job"}
        job["ok"] = ok
        job["output"] = output
        job["done"].set()
        return {"ok": True}

    # -- push speech -------------------------------------------------------
    def push_speech(self, target: str, text: str) -> dict:
        dev = self.resolve(target)
        if dev is None:
            return {"ok": False, "output": f"no device called '{target}'"}
        if not dev.online:
            return {"ok": False, "output": f"{dev.name} is offline"}
        with dev.cond:
            dev.speech.append(text)
            dev.cond.notify_all()
        return {"ok": True, "output": f"queued for {dev.name}", "device": dev.name}

    def take_speech(self, name: str, wait: float) -> list[str]:
        dev = self._get(name)
        if dev is None:
            return []
        deadline = time.monotonic() + wait
        with dev.cond:
            while not dev.speech:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                dev.cond.wait(remaining)
            taken = list(dev.speech)
            dev.speech.clear()
        return taken

    # -- wake on lan -------------------------------------------------------
    def wake(self, target: str) -> dict:
        dev = self.resolve(target)
        mac = dev.mac if dev else self.macs.get((target or "").strip().lower())
        if not mac:
            return {"ok": False,
                    "output": f"no MAC address on file for '{target}'. "
                              f"Start the hub with --mac {target}=AA:BB:CC:DD:EE:FF"}
        if dev and dev.online:
            return {"ok": True, "output": f"{dev.name} is already awake"}
        try:
            return {"ok": True, "output": wake_on_lan(
                mac, broadcast=self.args.broadcast)}
        except Exception as exc:                       # noqa: BLE001
            return {"ok": False, "output": f"wake failed: {exc}"}

    # -- brain -------------------------------------------------------------
    def _install_shim(self) -> str:
        """Write a `jarvis-device` launcher and return its directory.

        Saves the user from installing anything on PATH by hand.
        """
        state = os.path.expanduser(self.args.state_dir)
        bin_dir = os.path.join(state, "bin")
        os.makedirs(bin_dir, exist_ok=True)
        target = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                              "jarvis_device.py"))
        if os.name == "nt":
            path = os.path.join(bin_dir, "jarvis-device.cmd")
            body = f'@echo off\r\n"{sys.executable}" "{target}" %*\r\n'
        else:
            path = os.path.join(bin_dir, "jarvis-device")
            body = f'#!/bin/sh\nexec "{sys.executable}" "{target}" "$@"\n'
        with open(path, "w", newline="") as fh:
            fh.write(body)
        if os.name != "nt":
            os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP)
        return bin_dir

    def _brain_env(self, asking_device: str) -> dict:
        env = dict(os.environ)
        env["PATH"] = self.shim_dir + os.pathsep + env.get("PATH", "")
        env["JARVIS_HUB"] = f"http://127.0.0.1:{self.args.port}"
        env["JARVIS_ASKING_DEVICE"] = asking_device
        if protocol.token():
            env[protocol.TOKEN_ENV] = protocol.token()
        return env

    def _system_prompt(self, asking_device: str) -> str:
        roster = self.roster()
        lines = [f"\n\nThe user is speaking from the device named "
                 f"'{asking_device}'. Devices currently known to you:"]
        for dev in roster:
            state = "online" if dev["online"] else "OFFLINE"
            actions = ", ".join(a["name"] for a in dev["actions"]) or "none"
            wake = " (can be woken remotely)" if dev["can_wake"] else ""
            lines.append(f"- {dev['name']} [{dev['platform']}, {state}]{wake}: "
                         f"{actions}")
        if not roster:
            lines.append("- (none registered yet)")
        return VOICE_SYSTEM_PROMPT + DEVICE_PROMPT + "\n".join(lines)

    def ask(self, device: str, text: str) -> dict:
        with self.brain_lock:
            cmd = ["claude", "-p", text,
                   "--output-format", "json",
                   "--append-system-prompt", self._system_prompt(device),
                   "--allowed-tools", "Bash(jarvis-device:*)",
                   "--permission-mode", "default",
                   "--max-turns", str(self.args.max_turns)]
            if self.args.claude_model:
                cmd += ["--model", self.args.claude_model]
            if self.session_id:
                cmd += ["--resume", self.session_id]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=self.args.brain_timeout,
                                      env=self._brain_env(device))
            except FileNotFoundError:
                return {"ok": False,
                        "reply": "The claude command is not installed on the hub."}
            except subprocess.TimeoutExpired:
                return {"ok": False, "reply": "The model took too long to answer."}
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()[:300]
                print(f"[hub] claude failed: {detail}")
                # a stale session id is the usual cause - drop it and let the
                # next turn start fresh rather than failing forever
                if self.session_id and "session" in detail.lower():
                    self.session_id = None
                return {"ok": False, "reply": "The model call failed."}
            try:
                reply = self._parse(proc.stdout)
            except RuntimeError as exc:
                return {"ok": False, "reply": str(exc)}
            return {"ok": True, "reply": reply, "session": self.session_id}

    def _parse(self, stdout: str) -> str:
        stdout = (stdout or "").strip()
        if not stdout:
            raise RuntimeError("The model returned nothing.")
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
            raise RuntimeError("The model reported an error.")
        for key in ("result", "text", "response"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return stdout

    def reset(self) -> dict:
        with self.brain_lock:
            self.session_id = None
        return {"ok": True}


# --------------------------------------------------------------------------
# http layer
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    hub: Hub = None            # type: ignore[assignment]
    server_version = "jarvis-hub/1"

    def log_message(self, fmt, *args) -> None:       # quieter default logging
        if self.hub.args.verbose:
            sys.stderr.write("[hub] %s\n" % (fmt % args))

    # -- helpers -----------------------------------------------------------
    def _authorised(self) -> bool:
        expected = protocol.token()
        if not expected:
            return True
        return self.headers.get(protocol.TOKEN_HEADER, "") == expected

    def _send(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return {}
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode() or "{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    def _query(self) -> dict:
        return {k: v[0] for k, v in
                parse_qs(urlparse(self.path).query).items()}

    def _wait_seconds(self, params: dict) -> float:
        try:
            return max(0.0, min(float(params.get("wait", protocol.POLL_HOLD_SECONDS)),
                                protocol.POLL_HOLD_SECONDS))
        except (TypeError, ValueError):
            return protocol.POLL_HOLD_SECONDS

    # -- routes ------------------------------------------------------------
    def do_GET(self) -> None:                          # noqa: N802
        route = urlparse(self.path).path
        if route == "/health":
            return self._send({"ok": True, "devices": len(self.hub.devices),
                               "protocol": protocol.PROTOCOL_VERSION})
        if not self._authorised():
            return self._send({"error": "bad token"}, 401)
        params = self._query()
        if route == "/devices":
            return self._send({"devices": self.hub.roster()})
        if route == "/jobs":
            jobs = self.hub.take_jobs(params.get("device", ""),
                                      self._wait_seconds(params))
            return self._send({"jobs": jobs})
        if route == "/speech":
            texts = self.hub.take_speech(params.get("device", ""),
                                         self._wait_seconds(params))
            return self._send({"texts": texts})
        return self._send({"error": "not found"}, 404)

    def do_POST(self) -> None:                         # noqa: N802
        route = urlparse(self.path).path
        if not self._authorised():
            return self._send({"error": "bad token"}, 401)
        body = self._body()
        if route == "/register":
            return self._send(self.hub.register(
                body.get("device", ""), body.get("platform", ""),
                body.get("capabilities", []), body.get("mac", "")))
        if route == "/ask":
            text = (body.get("text") or "").strip()
            if not text:
                return self._send({"ok": False, "reply": "nothing to ask"}, 400)
            return self._send(self.hub.ask(body.get("device", "unknown"), text))
        if route == "/dispatch":
            try:
                timeout = max(1.0, min(float(body.get("timeout", 30)), 60.0))
            except (TypeError, ValueError):
                timeout = 30.0
            return self._send(self.hub.dispatch(
                str(body.get("target", "")), str(body.get("action", "")),
                str(body.get("arg", "")), timeout))
        if route == "/result":
            return self._send(self.hub.complete(
                body.get("id", ""), bool(body.get("ok")),
                str(body.get("output", ""))))
        if route == "/speak":
            return self._send(self.hub.push_speech(
                body.get("target", ""), str(body.get("text", ""))))
        if route == "/wake":
            return self._send(self.hub.wake(body.get("target", "")))
        if route == "/reset":
            return self._send(self.hub.reset())
        return self._send({"error": "not found"}, 404)


def parse_mac(values: list[str] | None) -> dict:
    out = {}
    for item in values or []:
        if "=" not in item:
            raise SystemExit(f"--mac needs name=MAC, got '{item}'")
        name, mac = item.split("=", 1)
        out[name.strip().lower()] = mac.strip()
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="jarvis hub")
    p.add_argument("--bind", default="127.0.0.1",
                   help="0.0.0.0 to accept other machines (needs JARVIS_TOKEN)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--claude-model", default=None)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--brain-timeout", type=int, default=180)
    p.add_argument("--broadcast", default="255.255.255.255",
                   help="wake-on-LAN broadcast address, e.g. 192.168.2.255")
    p.add_argument("--mac", action="append", metavar="NAME=AA:BB:CC:DD:EE:FF",
                   help="MAC address for wake-on-LAN, repeatable")
    p.add_argument("--state-dir", default="~/.jarvis")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    args.mac = parse_mac(args.mac)
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.bind not in ("127.0.0.1", "localhost", "::1") and not protocol.token():
        print("refusing to listen on a network interface without a token.\n"
              "  export JARVIS_TOKEN=$(python3 -c \"import secrets;"
              "print(secrets.token_urlsafe(24))\")\n"
              "then use the same value on every client.", file=sys.stderr)
        return 2
    if shutil.which("claude") is None:
        print("warning: `claude` is not on PATH - the hub will register "
              "devices but cannot answer questions.", file=sys.stderr)

    hub = Hub(args)
    Handler.hub = hub
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    server.daemon_threads = True
    print(f"[hub] listening on http://{args.bind}:{args.port}")
    print(f"[hub] device shim: {hub.shim_dir}/jarvis-device")
    print(f"[hub] auth: {'token required' if protocol.token() else 'OPEN (loopback only)'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[hub] stopping")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
