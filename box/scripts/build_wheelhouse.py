"""Download the wheels that the in-box Pydantic AI runtime needs (Debian/glibc, aarch64, CPython 3.12) into box/wheels.

The microVM has no internet, so the runtime is installed from this folder, offline. Run once from box/.venv: python scripts/build_wheelhouse.py
"""

import subprocess
import sys
from pathlib import Path

dest = Path(__file__).parents[1] / "wheels"
dest.mkdir(exist_ok=True)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "download",
        "-q",
        "-d",
        str(dest),
        "--python-version",
        "3.12",
        "--implementation",
        "cp",
        "--abi",
        "cp312",
        "--platform",
        "manylinux2014_aarch64",
        "--platform",
        "manylinux_2_17_aarch64",
        "--platform",
        "manylinux_2_28_aarch64",
        "--only-binary=:all:",
        "pydantic-ai-slim[openai]",
    ],
    check=True,
)
print(f"{len(list(dest.glob('*.whl')))} wheels in {dest}")
