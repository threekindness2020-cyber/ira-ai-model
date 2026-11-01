#!/usr/bin/env python3
"""Import every module AND every test file, and say which third-party package is missing.

WHY THIS EXISTS. `ira_ai/face.py` imports Pillow. Pillow was installed in the dev pod and not
declared anywhere, so the suite passed locally and failed on the runner with a bare
ModuleNotFoundError. Then the same thing happened again with pymupdf — and the second time, the
package-only check still passed, because `documents.py` imports pymupdf lazily inside a function.
Importing the package proves the package imports; it does not prove the suite can start.

So this walks both: every module under ira_ai, and every tests/test_*.py. Importing a test module
runs its top-level imports and nothing else — the tests themselves only run under `__main__`.

    python3 tools/check_deps.py            # exit 1 and name what is missing
"""
from __future__ import annotations

import glob
import importlib
import os
import pkgutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

#: import name -> pip package, for the ones where they differ
THIRD_PARTY = {"torch": "torch", "PIL": "pillow", "numpy": "numpy",
               "pymupdf": "pymupdf", "fitz": "pymupdf",
               "rapidocr_onnxruntime": "rapidocr-onnxruntime"}


def _names():
    import ira_ai

    out = [m.name for m in pkgutil.walk_packages(ira_ai.__path__, prefix="ira_ai.")]
    for path in sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py"))):
        out.append(os.path.basename(path)[:-3])          # tests/ is on sys.path? no — import by file
    return out


def main() -> int:
    import ira_ai

    missing, failed = [], []
    targets = [("module", m.name) for m in pkgutil.walk_packages(ira_ai.__path__, prefix="ira_ai.")]
    for path in sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py"))):
        targets.append(("test", path))

    for kind, target in targets:
        try:
            if kind == "module":
                importlib.import_module(target)
            else:
                name = "depcheck_" + os.path.basename(target)[:-3]
                spec = importlib.util.spec_from_file_location(name, target)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
        except ModuleNotFoundError as e:
            top = (e.name or "").split(".")[0]
            pkg = THIRD_PARTY.get(top, top)
            if (top, pkg) not in missing:
                missing.append((top, pkg))
        except SystemExit:
            pass                                          # a suite that exits early is not a dep gap
        except Exception as e:
            failed.append((os.path.basename(target), f"{type(e).__name__}: {e}"))

    if missing:
        print("missing dependencies — add them to requirements.txt and to every workflow that runs "
              "the suite:", file=sys.stderr)
        for top, pkg in missing:
            print(f"  {top:<22} pip install {pkg}", file=sys.stderr)
    if failed:
        print("\nfiles that failed to import for another reason:", file=sys.stderr)
        for name, err in failed:
            print(f"  {name}: {err}", file=sys.stderr)
    if not missing and not failed:
        print(f"every ira_ai module and every test file imports "
              f"({len(targets)} files); no third-party package is missing")
    return 0 if not missing and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
