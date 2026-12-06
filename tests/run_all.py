"""Führt alle Tests nacheinander aus (einfacher Test-Runner).

Ausführen:  python tests\run_all.py
Exit-Code 0 = alles ok.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TESTS = [
    "test_smoke.py",
    "test_presort.py",
    "test_clustering.py",
    "test_rating.py",
    "test_review.py",
    "test_captioning.py",
    "test_export.py",
    "test_scale.py",
]

HERE = Path(__file__).resolve().parent


def main() -> int:
    failed = []
    for name in TESTS:
        path = HERE / name
        if not path.exists():
            print(f"ÜBERSPRINGEN (fehlt): {name}")
            continue
        print(f"\n=== {name} ===")
        proc = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace",
        )
        tail = (proc.stdout or "").strip().splitlines()[-1:] or [""]
        print(tail[0])
        if proc.returncode != 0:
            failed.append(name)
            print("STDERR (ende):",
                  (proc.stderr or "").strip().splitlines()[-3:])
    print()
    if failed:
        print(f"FEHLGESCHLAGEN: {', '.join(failed)}")
        return 1
    print("ALLE TESTS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())