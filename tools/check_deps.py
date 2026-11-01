#!/usr/bin/env python3
"""Import every module and say which third-party package is missing.

WHY THIS EXISTS. `ira_ai/face.py` imports Pillow. Pillow was installed in the dev pod and not
declared anywhere, so the suite passed locally and failed on the runner with a bare
ModuleNotFoundError — the same failure this repo already had once with torch. A missing dependency
should be caught by a step that names it, not discovered by whichever test happens to import it
first.

    python3 tools/check_deps.py            # exit 1 and name what is missing
"""
from __future__ import annotations

import importlib
import os
import pkgutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

THIRD_PARTY = {"torch": "torch", "PIL": "pillow"}


def main() -> int:
    import ira_ai

    missing, failed = [], []
    for mod in pkgutil.walk_packages(ira_ai.__path__, prefix="ira_ai."):
        name = mod.name
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as e:
            top = (e.name or "").split(".")[0]
            pkg = THIRD_PARTY.get(top, top)
            if (top, pkg) not in missing:
                missing.append((top, pkg))
        except Exception as e:                       # a module that imports but explodes is different
            failed.append((name, f"{type(e).__name__}: {e}"))

    if missing:
        print("missing dependencies — add them to requirements.txt and to every workflow that runs "
              "the suite:", file=sys.stderr)
        for top, pkg in missing:
            print(f"  {top:<12} pip install {pkg}", file=sys.stderr)
    if failed:
        print("\nmodules that failed to import for another reason:", file=sys.stderr)
        for name, err in failed:
            print(f"  {name}: {err}", file=sys.stderr)
    if not missing and not failed:
        print("every ira_ai module imports; no third-party package is missing")
    return 0 if not missing and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
