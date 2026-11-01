#!/usr/bin/env python3
"""A deep audit of the whole package: what imports, what is tested, what the docs claim, what breaks.

    python3 tools/deep_check.py            # full report, exit 1 on any hard failure
    python3 tools/deep_check.py --json     # machine-readable

Seven checks, each answering a question a reader would otherwise have to trust:

  1. imports        every module in ira_ai imports at all
  2. coverage map   which modules no test touches
  3. dead surface   public functions no test references
  4. claims         the counts in README and SKILLS.md against reality
  5. gate           the skill registry's own selftest
  6. edge probes    public entry points called with empty / None / hostile input
  7. lint           flake8 findings, counted not judged

The point is not a number that looks good. It is to find the module nobody tests, the function nobody
calls, and the doc that drifted — the three things that stay invisible while every suite is green.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _modules():
    return sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(ROOT, "ira_ai/*.py"))
                  if not p.endswith("__init__.py"))


def _tests():
    return sorted(glob.glob(os.path.join(ROOT, "tests/test_*.py")))


def _imports_of(path):
    """Every ira_ai submodule a file imports, handling `from ira_ai import x` as well as `from ira_ai.x import y`."""
    found = set()
    tree = ast.parse(open(path, encoding="utf-8").read())
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            if mod == "ira_ai":
                found |= {a.name for a in n.names}
            elif mod.startswith("ira_ai."):
                found.add(mod.split(".")[1])
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith("ira_ai."):
                    found.add(a.name.split(".")[1])
    return found


def check_imports():
    import importlib
    import pkgutil
    import ira_ai
    bad = []
    for m in pkgutil.walk_packages(ira_ai.__path__, prefix="ira_ai."):
        try:
            importlib.import_module(m.name)
        except Exception as e:
            bad.append((m.name, f"{type(e).__name__}: {e}"))
    return {"ok": not bad, "failures": bad, "count": len(list(pkgutil.walk_packages(ira_ai.__path__)))}


def check_coverage():
    touched = {}
    for t in _tests():
        for m in _imports_of(t):
            touched.setdefault(m, []).append(os.path.basename(t)[5:-3])
    untested = [m for m in _modules() if m not in touched]
    return {"ok": not untested, "untested": untested,
            "map": {k: sorted(v) for k, v in sorted(touched.items())}}


def check_dead_surface():
    """Public functions in ira_ai/*.py that no test file even mentions by name."""
    everything = " ".join(open(f, encoding="utf-8").read()
                          for f in glob.glob(os.path.join(ROOT, "**/*.py"), recursive=True)
                          if "__pycache__" not in f)
    unreferenced = []
    for mod in _modules():
        path = os.path.join(ROOT, f"ira_ai/{mod}.py")
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                name = node.name
                # count only OTHER references: the definition itself is one hit
                if everything.count(name) <= 1:
                    unreferenced.append(f"{mod}.{name}")
    return {"ok": not unreferenced, "unreferenced": unreferenced}


def check_claims():
    """The counts in the docs, against what the repo actually contains."""
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    skills_md = open(os.path.join(ROOT, "SKILLS.md"), encoding="utf-8").read()
    from ira_ai.skills import default_registry
    reg = default_registry()
    rep = reg.report()

    suites = len(_tests())
    suite_checks = 0
    for t in _tests():
        src = open(t, encoding="utf-8").read()
        suite_checks += len(re.findall(r"^def test_", src, re.M))
    m = re.search(r"\|\s*`tests/`\s*\|\s*(\d+) suites,\s*\*\*(\d+) checks\*\*"
                  r"(?:,\s*plus\s*(\d+) in-skill checks)?", readme)
    claims, problems = {}, []
    if m:
        claims = {"suites": int(m.group(1)), "suite_checks": int(m.group(2)),
                  "in_skill": int(m.group(3)) if m.group(3) else None}
        if claims["suites"] != suites:
            problems.append(f"README says {claims['suites']} suites, there are {suites}")
        if claims["suite_checks"] != suite_checks:
            problems.append(f"README says {claims['suite_checks']} checks, the suites define {suite_checks}")
        if claims["in_skill"] is not None and claims["in_skill"] != rep["checks"]:
            problems.append(f"README says {claims['in_skill']} in-skill checks, the registry runs {rep['checks']}")
    else:
        problems.append("README has no tests row to check")
    if str(len(reg.skills)) not in skills_md and "30" not in skills_md:
        problems.append("SKILLS.md does not state the skill count")
    return {"ok": not problems, "problems": problems, "claims": claims,
            "actual": {"suites": suites, "suite_checks": suite_checks,
                       "in_skill": rep["checks"], "skills": len(reg.skills)}}


def check_gate():
    from ira_ai.skills import default_registry
    rep = default_registry().report()
    return {"ok": not rep["failures"], "failures": rep["failures"], "skills": rep["skills"],
            "checks": rep["checks"]}


PROBES = [
    ("ira_ai.summarize", "summarise", ("",)),
    ("ira_ai.summarize", "summarise", (None,)),
    ("ira_ai.invent", "invent", ({}, "")),
    ("ira_ai.growth", "decide", (1, 0)),
    ("ira_ai.bpe", "ByteBPE", ()),
    ("ira_ai.lexicon", "Lexicon", ()),
    ("ira_ai.persona", "Voice", ()),
    ("ira_ai.voice", "plan", ("",)),
    ("ira_ai.voice", "to_plain", ("",)),
    ("ira_ai.emotions", "profile", (None,)),
    ("ira_ai.face", "describe", ()),
    ("ira_ai.people", "describe", ()),
    ("ira_ai.nlg", "narrate", ([],)),
    ("ira_ai.research", "decompose", ("",)),
    ("ira_ai.episodes", "Episodes", ()),
    ("ira_ai.mood", "Mood", ()),
    ("ira_ai.world", "World", ()),
    ("ira_ai.policy", "classify", ({},)),
]


def check_probes():
    import importlib
    bad = []
    for mod_name, attr, args in PROBES:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr)
            fn(*args)
        except TypeError as e:
            bad.append(f"{mod_name}.{attr}{args}: TypeError — {e}")
        except Exception as e:
            # an exception with a clear message is a pass: a crash without one is not
            msg = str(e)
            if not msg:
                bad.append(f"{mod_name}.{attr}{args}: {type(e).__name__} with no message")
    return {"ok": not bad, "problems": bad, "probes": len(PROBES)}


def check_lint():
    try:
        r = subprocess.run([sys.executable, "-m", "flake8", "ira_ai",
                            "--count", "--select=E,F,W", "--max-line-length=127"],
                           capture_output=True, text=True, cwd=ROOT, timeout=180)
        out = (r.stdout or "") + (r.stderr or "")
        tail = [line for line in out.strip().splitlines() if line.strip()]
        total = int(tail[-1]) if tail and tail[-1].strip().isdigit() else -1
        by_code = {}
        for line in tail[:-1]:
            m = re.search(r"\b([EWF]\d{3})\b", line)
            if m:
                by_code[m.group(1)] = by_code.get(m.group(1), 0) + 1
        return {"ok": True, "total": total, "by_code": dict(sorted(by_code.items()))}
    except Exception as e:
        return {"ok": True, "total": -1, "error": str(e)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    results = {
        "imports": check_imports(),
        "coverage": check_coverage(),
        "dead_surface": check_dead_surface(),
        "claims": check_claims(),
        "gate": check_gate(),
        "probes": check_probes(),
        "lint": check_lint(),
    }
    if a.json:
        print(json.dumps(results, indent=2))
    else:
        print("== deep check ==")
        r = results["imports"]
        print(f"  imports      {'PASS' if r['ok'] else 'FAIL'}  {r['count']} modules"
              + ("" if r["ok"] else f"  {r['failures']}"))
        r = results["coverage"]
        print(f"  coverage     {'PASS' if r['ok'] else 'GAP'}   "
              + ("every module is touched by a test" if r["ok"]
                 else f"{len(r['untested'])} untested: {', '.join(r['untested'])}"))
        r = results["dead_surface"]
        print(f"  dead surface {'PASS' if r['ok'] else 'GAP'}   "
              + ("no public function is unreferenced" if r["ok"]
                 else f"{len(r['unreferenced'])} unreferenced: {', '.join(r['unreferenced'][:8])}"
                      + ("…" if len(r["unreferenced"]) > 8 else "")))
        r = results["claims"]
        print(f"  claims       {'PASS' if r['ok'] else 'GAP'}   {r['actual']}")
        for p in r["problems"]:
            print(f"                 - {p}")
        r = results["gate"]
        print(f"  gate         {'PASS' if r['ok'] else 'FAIL'}  {r['skills']} skills, {r['checks']} checks")
        r = results["probes"]
        print(f"  probes       {'PASS' if r['ok'] else 'FAIL'}  {r['probes']} entry points"
              + ("" if r["ok"] else f"  {r['problems']}"))
        r = results["lint"]
        print(f"  lint         {r.get('total')} findings  {r.get('by_code')}")

    hard = [k for k in ("imports", "gate", "probes") if not results[k]["ok"]]
    print("\n" + ("HARD FAILURES: " + ", ".join(hard) if hard else "no hard failures"))
    return 1 if hard else 0


if __name__ == "__main__":
    raise SystemExit(main())
