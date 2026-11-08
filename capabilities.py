"""Allowlisted, named actions a client will perform on request.

Design rule: the brain can never send a shell string to a device. It can only
name an action that exists in this file. Free-form shell is opt-in
(`--allow-shell`) and still restricted to an explicit allowlist file.
"""

from __future__ import annotations

import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable

TIMEOUT = 20


def current_platform() -> str:
    system = platform.system()
    return {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}.get(
        system, system.lower())


# --------------------------------------------------------------------------
# process helpers
# --------------------------------------------------------------------------
def sh(args: list[str], timeout: int = TIMEOUT) -> str:
    """Run a command with no shell interpretation and return its output."""
    proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        raise RuntimeError(err or out or f"exit {proc.returncode}")
    return out or err


def escape_powershell(text: str) -> str:
    """Make text safe inside a PowerShell single-quoted string literal."""
    return text.replace("`", "``").replace("'", "''").replace("\r", " ").replace(
        "\n", " ")


def escape_applescript(text: str) -> str:
    """Make text safe inside an AppleScript double-quoted string literal."""
    return text.replace("\\", "\\\\").replace('"', '\\"').replace(
        "\r", " ").replace("\n", " ")


def powershell(script: str, timeout: int = TIMEOUT) -> str:
    exe = shutil.which("pwsh") or shutil.which("powershell")
    if not exe:
        raise RuntimeError("powershell not found")
    return sh([exe, "-NoProfile", "-NonInteractive", "-Command", script], timeout)


def osascript(script: str, timeout: int = TIMEOUT) -> str:
    return sh(["osascript", "-e", script], timeout)


def head(text: str, lines: int = 12) -> str:
    rows = [r for r in text.splitlines() if r.strip()]
    if len(rows) <= lines:
        return "\n".join(rows)
    return "\n".join(rows[:lines] + [f"... ({len(rows) - lines} more lines)"])


# --------------------------------------------------------------------------
# capability registry
# --------------------------------------------------------------------------
@dataclass
class Capability:
    name: str
    help: str
    handler: Callable[[str], str]
    takes_arg: bool = False
    platforms: tuple[str, ...] = field(default_factory=tuple)   # empty = all


class Capabilities:
    def __init__(self, speak: Callable[[str], None] | None = None,
                 allow_shell: bool = False,
                 shell_allowlist: list[str] | None = None,
                 plat: str | None = None) -> None:
        self.speak = speak
        self.allow_shell = allow_shell
        self.shell_allowlist = [c.strip() for c in (shell_allowlist or []) if c.strip()]
        self.platform = plat or current_platform()
        self._caps: dict[str, Capability] = {}
        self._register_common()
        if self.platform == "macos":
            self._register_macos()
        elif self.platform == "windows":
            self._register_windows()
        elif self.platform == "linux":
            self._register_linux()
        if self.allow_shell and self.shell_allowlist:
            self._add(Capability("shell", "run one allowlisted shell command",
                                 self._shell, takes_arg=True))

    # -- registry ----------------------------------------------------------
    def _add(self, cap: Capability) -> None:
        self._caps[cap.name] = cap

    def names(self) -> list[str]:
        return sorted(self._caps)

    def describe(self) -> list[dict]:
        return [{"name": c.name, "help": c.help, "takes_arg": c.takes_arg}
                for c in sorted(self._caps.values(), key=lambda c: c.name)]

    def run(self, action: str, arg: str = "") -> tuple[bool, str]:
        cap = self._caps.get(action)
        if cap is None:
            return False, (f"unknown action '{action}'. available: "
                           f"{', '.join(self.names())}")
        if cap.takes_arg and not arg:
            return False, f"action '{action}' needs an argument"
        try:
            return True, cap.handler(arg)
        except subprocess.TimeoutExpired:
            return False, f"action '{action}' timed out"
        except Exception as exc:                       # noqa: BLE001
            return False, f"action '{action}' failed: {exc}"

    # -- common ------------------------------------------------------------
    def _register_common(self) -> None:
        self._add(Capability("status", "hostname, OS and uptime", self._status))
        self._add(Capability("disk", "free disk space", self._disk))
        self._add(Capability("top", "top processes by CPU", self._top))
        self._add(Capability("notify", "show a desktop notification",
                             self._notify, takes_arg=True))
        self._add(Capability("say", "speak a message out loud on this device",
                             self._say, takes_arg=True))
        self._add(Capability("lock", "lock the screen", self._lock))
        self._add(Capability("sleep", "put the machine to sleep", self._sleep))

    def _status(self, _arg: str = "") -> str:
        bits = [f"host {socket.gethostname().split('.')[0]}",
                f"os {platform.system()} {platform.release()}"]
        try:
            if self.platform == "windows":
                boot = powershell(
                    "(Get-CimInstance Win32_OperatingSystem).LastBootUpTime")
                bits.append(f"booted {boot}")
            else:
                bits.append(sh(["uptime"]))
        except Exception as exc:                       # noqa: BLE001
            bits.append(f"uptime unavailable ({exc})")
        return "; ".join(bits)

    def _disk(self, _arg: str = "") -> str:
        if self.platform == "windows":
            return head(powershell(
                "Get-PSDrive -PSProvider FileSystem | "
                "Select-Object Name,"
                "@{n='UsedGB';e={[math]::Round($_.Used/1GB,1)}},"
                "@{n='FreeGB';e={[math]::Round($_.Free/1GB,1)}} | Format-Table"))
        return head(sh(["df", "-h"]))

    def _top(self, _arg: str = "") -> str:
        if self.platform == "windows":
            return head(powershell(
                "Get-Process | Sort-Object CPU -Descending | "
                "Select-Object -First 5 Name,"
                "@{n='CPU';e={[math]::Round($_.CPU,1)}},"
                "@{n='MemMB';e={[math]::Round($_.WorkingSet/1MB,0)}} | Format-Table"))
        return head(sh(["ps", "-Ao", "pcpu,rss,comm", "-r"]), lines=6)

    def _notify(self, message: str) -> str:
        message = message[:200]
        if self.platform == "macos":
            osascript(f'display notification "{escape_applescript(message)}" '
                      f'with title "jarvis"')
        elif self.platform == "windows":
            try:
                safe = escape_powershell(message)
                powershell(
                    "[reflection.assembly]::LoadWithPartialName("
                    "'System.Windows.Forms') | Out-Null; "
                    "[reflection.assembly]::LoadWithPartialName("
                    "'System.Drawing') | Out-Null; "
                    "$n = New-Object System.Windows.Forms.NotifyIcon; "
                    "$n.Icon = [System.Drawing.SystemIcons]::Information; "
                    "$n.Visible = $true; "
                    f"$n.ShowBalloonTip(6000, 'jarvis', '{safe}', 'Info'); "
                    "Start-Sleep -Seconds 6; $n.Dispose()")
            except Exception:                          # noqa: BLE001
                return self._say(message)              # fall back to voice
        elif shutil.which("notify-send"):
            sh(["notify-send", "jarvis", message])     # argv, no shell
        else:
            return self._say(message)
        return f"notified: {message}"

    def _say(self, message: str) -> str:
        if self.speak is None:
            return "no voice available on this device"
        self.speak(message[:500])
        return f"spoke: {message[:80]}"

    def _lock(self, _arg: str = "") -> str:
        if self.platform == "macos":
            osascript('tell application "System Events" to keystroke "q" '
                      'using {command down, control down}')
        elif self.platform == "windows":
            sh(["rundll32.exe", "user32.dll,LockWorkStation"])
        elif shutil.which("loginctl"):
            sh(["loginctl", "lock-session"])
        else:
            raise RuntimeError("no lock method for this platform")
        return "screen locked"

    def _sleep(self, _arg: str = "") -> str:
        if self.platform == "macos":
            sh(["pmset", "sleepnow"])
        elif self.platform == "windows":
            # note: hibernates instead if hibernation is enabled
            sh(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"])
        elif shutil.which("systemctl"):
            sh(["systemctl", "suspend"])
        else:
            raise RuntimeError("no sleep method for this platform")
        return "going to sleep"

    # -- macOS -------------------------------------------------------------
    def _register_macos(self) -> None:
        self._add(Capability("battery", "battery percentage and state",
                             lambda _a="": sh(["pmset", "-g", "batt"])))
        self._add(Capability("volume", "set output volume 0-100",
                             self._volume_mac, takes_arg=True))
        self._add(Capability("screen-off", "turn the display off",
                             lambda _a="": (sh(["pmset", "displaysleepnow"]),
                                            "display off")[1]))

    def _volume_mac(self, arg: str) -> str:
        level = self._parse_level(arg)
        osascript(f"set volume output volume {level}")
        return f"volume {level}"

    # -- Windows -----------------------------------------------------------
    def _register_windows(self) -> None:
        self._add(Capability("gpu", "GPU utilisation and temperature", self._gpu))
        self._add(Capability("volume", "volume up, down or mute",
                             self._volume_windows, takes_arg=True))

    def _gpu(self, _arg: str = "") -> str:
        if not shutil.which("nvidia-smi"):
            return "nvidia-smi not installed"
        return sh(["nvidia-smi",
                   "--query-gpu=name,utilization.gpu,memory.used,memory.total,"
                   "temperature.gpu",
                   "--format=csv,noheader"])

    def _volume_windows(self, arg: str) -> str:
        word = arg.strip().lower()
        keys = {"up": "$w.SendKeys([char]175)" * 1,
                "down": "$w.SendKeys([char]174)",
                "mute": "$w.SendKeys([char]173)"}
        if word not in keys:
            return "volume takes: up, down or mute"
        repeat = 5 if word in ("up", "down") else 1   # ~10% per step
        powershell("$w = New-Object -ComObject WScript.Shell; " +
                   f"1..{repeat} | ForEach-Object {{ {keys[word]} }}")
        return f"volume {word}"

    # -- Linux -------------------------------------------------------------
    def _register_linux(self) -> None:
        if shutil.which("nvidia-smi"):
            self._add(Capability("gpu", "GPU utilisation", self._gpu))

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _parse_level(arg: str) -> int:
        digits = "".join(ch for ch in arg if ch.isdigit())
        if not digits:
            raise RuntimeError("volume needs a number 0-100")
        return max(0, min(100, int(digits)))

    def _shell(self, command: str) -> str:
        command = command.strip()
        if command not in self.shell_allowlist:
            return (f"'{command}' is not in the shell allowlist. allowed: "
                    f"{', '.join(self.shell_allowlist)}")
        return head(sh(command.split()))


def wake_on_lan(mac: str, broadcast: str = "255.255.255.255",
                port: int = 9) -> str:
    """Send a magic packet. Runs on the hub, not on the sleeping machine."""
    clean = mac.replace(":", "").replace("-", "").replace(".", "").strip()
    if len(clean) != 12 or not all(c in "0123456789abcdefABCDEF" for c in clean):
        raise ValueError(f"bad MAC address: {mac}")
    packet = b"\xff" * 6 + bytes.fromhex(clean) * 16
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.sendto(packet, (broadcast, port))
    finally:
        sock.close()
    return f"magic packet sent to {mac} via {broadcast}"


if __name__ == "__main__":                             # quick manual check
    caps = Capabilities()
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    ok, out = caps.run(action, " ".join(sys.argv[2:]))
    print(("" if ok else "error: ") + out)
    sys.exit(0 if ok else 1)
