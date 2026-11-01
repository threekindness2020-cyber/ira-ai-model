#!/usr/bin/env python3
"""Would CI go red? Run the same gates, in the same order, before pushing.

    python3 tools/preflight.py            # everything CI runs
    python3 tools/preflight.py --fast     # skip the suite (deps, lint and the audit only)

WHY THIS EXISTS. Twice in one session a push went red for a reason the local suite could not see:
torch undeclared, then Pillow, then pymupdf — each time the tests passed here and died on the runner.
Reading the Actions page afterwards is not a fix; running the same checks in the same order before
pushing is.

Each gate prints PASS or FAIL and, on failure, the exact command to reproduce it. It stops at the
first failure, because the later gates are meaningless once an earlier one is broken.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GATES = [
    ("dependencies declared", [sys.executable, "tools/check_deps.py"],
     "a module or test file imports a package nobody declared"),
    ("lint (strict)", [sys.executable, "-m", "flake8", ".",
                       "--count", "--select=E9,F63,F7,F82", "--show-source"],
     "syntax errors or undefined names — CI stops here too"),
    ("lint (advisory)", [sys.executable, "-m", "flake8", ".", "--count", "--exit-zero",
                         "--max-complexity=10", "--max-line-length=127"],
     "style only; exit-zero, so this cannot fail the build"),
    ("every suite", ["bash", "run_tests.sh"], "a suite failed — read its own output above"),
    ("deep check", [sys.executable, "tools/deep_check.py"],
     "coverage, dead surface, doc claims or an edge probe regressed"),
]


def run_gate(name: str, cmd: list, why: str) -> bool:
    print(f"\n== {name} ==")
    print("   $ " + " ".join(c if " " not in c else repr(c) for c in cmd))
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    tail = [line for line in out.strip().splitlines() if line.strip()][-14:]
    for line in tail:
        print("   " + line[:160])
    ok = proc.returncode == 0
    print(f"   -> {'PASS' if ok else 'FAIL'}" + ("" if ok else f"  ({why})"))
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip the suite")
    a = ap.parse_args(argv)

    gates = [g for g in GATES if not (a.fast and g[0] == "every suite")]
    print(f"preflight: {len(gates)} gates, the same ones CI runs")
    for name, cmd, why in gates:
        if not run_gate(name, cmd, why):
            print(f"\nSTOP: '{name}' failed. Fix it before pushing — CI runs this same gate.")
            return 1
    print("\nall gates passed: CI should be green")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
