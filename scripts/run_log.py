"""Run log shared by the scripts: one JSON line per run appended to a .jsonl file,
so every batch can be traced back to its code, environment, parameters and results.

Read it with:
    import pandas as pd
    runs = pd.read_json("outputs/mirror_pairs/runs.jsonl", lines=True)
"""

import hashlib
import inspect
import json
import math
import platform
import subprocess
from importlib import metadata
from pathlib import Path

TRACKED_PACKAGES = [
    "f5-tts",
    "mlx-whisper",
    "silero-vad",
    "speechbrain",
    "torch",
    "torchaudio",
    "soxr",
    "soundfile",
    "numpy",
]


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict:
    """Commit and whether the working tree has uncommitted changes."""

    def run_git(*git_arguments: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *git_arguments], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    status = run_git("status", "--porcelain")
    return {
        "commit": run_git("rev-parse", "HEAD"),
        "branch": run_git("rev-parse", "--abbrev-ref", "HEAD"),
        "uncommitted_changes": bool(status) if status is not None else None,
    }


def code_state(script_paths: list[Path]) -> dict:
    """Git state plus a hash of each script, since scripts may not be committed yet."""
    return {
        "git": git_state(),
        "script_sha256": {
            str(Path(script_path).resolve().relative_to(Path.cwd().resolve())): file_sha256(Path(script_path))
            for script_path in script_paths
        },
        "uv_lock_sha256": file_sha256(Path("uv.lock")),
    }


def environment() -> dict:
    """Machine, Python and versions of the libraries that shape the output."""
    try:
        processor = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        processor = platform.processor()
    package_versions = {}
    for package_name in TRACKED_PACKAGES:
        try:
            package_versions[package_name] = metadata.version(package_name)
        except metadata.PackageNotFoundError:
            package_versions[package_name] = None
    return {
        "platform": platform.platform(),
        "processor": processor,
        "python": platform.python_version(),
        "packages": package_versions,
    }


def function_defaults(function) -> dict:
    """Default values of a function's parameters, keeping only those JSON can store."""
    defaults = {}
    for parameter_name, parameter in inspect.signature(function).parameters.items():
        default_value = parameter.default
        if default_value is inspect.Parameter.empty:
            continue
        if isinstance(default_value, float) and math.isinf(default_value):
            defaults[parameter_name] = str(default_value)
        elif isinstance(default_value, (int, float, str, bool, type(None))):
            defaults[parameter_name] = default_value
    return defaults


def append_record(log_path: Path, record: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log_file:
        log_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
