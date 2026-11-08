#!/usr/bin/env python3
"""CLI the brain uses to reach the user's other machines.

The hub allowlists exactly this one command prefix
(`--allowed-tools "Bash(jarvis-device:*)"`), so it is the only way the model
can touch a device. Output is plain text for the model to read.

    jarvis-device list
    jarvis-device run <device> <action> [argument...]
    jarvis-device say <device> <message...>
    jarvis-device wake <device>
"""

from __future__ import annotations

import os
import sys

import protocol

USAGE = __doc__.strip()


def hub() -> str:
    return protocol.DEFAULT_HUB


def cmd_list() -> int:
    data = protocol.call(hub(), "/devices", timeout=10)
    devices = data.get("devices", [])
    if not devices:
        print("No devices are registered with the hub.")
        return 0
    asking = os.environ.get("JARVIS_ASKING_DEVICE", "")
    for dev in devices:
        state = "online" if dev["online"] else (
            f"offline for {int(dev['seconds_since_seen'])}s")
        here = "  <- the user is speaking from here" if dev["name"] == asking else ""
        wake = ", can be woken remotely" if dev.get("can_wake") else ""
        print(f"{dev['name']} [{dev['platform']}, {state}{wake}]{here}")
        for action in dev.get("actions", []):
            arg = " <argument>" if action.get("takes_arg") else ""
            print(f"    {action['name']}{arg} - {action.get('help', '')}")
    return 0


def cmd_run(target: str, action: str, arg: str) -> int:
    result = protocol.call(hub(), "/dispatch",
                           {"target": target, "action": action, "arg": arg,
                            "timeout": 30},
                           timeout=45)
    output = result.get("output", "")
    if result.get("ok"):
        print(output or "done")
        return 0
    print(f"FAILED: {output}")
    return 1


def cmd_say(target: str, message: str) -> int:
    result = protocol.call(hub(), "/speak", {"target": target, "text": message},
                           timeout=15)
    if result.get("ok"):
        print(f"Spoken on {result.get('device', target)}.")
        return 0
    print(f"FAILED: {result.get('output', 'unknown error')}")
    return 1


def cmd_wake(target: str) -> int:
    result = protocol.call(hub(), "/wake", {"target": target}, timeout=15)
    print(result.get("output", ""))
    return 0 if result.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    verb, rest = argv[0], argv[1:]
    try:
        if verb == "list":
            return cmd_list()
        if verb == "run":
            if len(rest) < 2:
                print("usage: jarvis-device run <device> <action> [argument...]")
                return 2
            return cmd_run(rest[0], rest[1], " ".join(rest[2:]))
        if verb == "say":
            if len(rest) < 2:
                print("usage: jarvis-device say <device> <message...>")
                return 2
            return cmd_say(rest[0], " ".join(rest[1:]))
        if verb == "wake":
            if not rest:
                print("usage: jarvis-device wake <device>")
                return 2
            return cmd_wake(rest[0])
    except protocol.HubError as exc:
        print(f"FAILED: {exc}")
        return 1
    print(f"unknown command '{verb}'.\n{USAGE}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
