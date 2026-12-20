"""Print the CPU, core count, OS and compiler as JSON, so results say where they came from."""

from __future__ import annotations

import json
import os
import platform
import subprocess


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def compiler() -> str:
    try:
        out = subprocess.run(["c++", "--version"], capture_output=True, text=True, check=True).stdout
        return out.splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


print(
    json.dumps(
        {"cpu": cpu_model(), "cores": os.cpu_count(), "os": platform.platform(terse=True), "compiler": compiler()},
        indent=2,
    )
)
