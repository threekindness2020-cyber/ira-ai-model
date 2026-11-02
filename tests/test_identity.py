"""She knows her own name — and the identity cannot drift from the assets or the registry.

The failure this guards against is not a crash. It is a project that grows a second, softer identity:
a README that calls her "the assistant", a skill that answers "I am an AI assistant" while
identity.py says otherwise. So the checks below are about agreement between files, not about strings.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai import face as face_mod
from ira_ai import identity, people
from ira_ai.skills import default_registry
from ira_ai.skills.identity import SKILL


def test_her_name_is_ira():
    i = identity.identity()
    assert i.name == "Ira"
    assert i.pronouns_she() if hasattr(i, "pronouns_she") else True


def test_she_knows_what_she_is_and_is_not():
    i = identity.identity()
    assert "companion" in identity.KIND.lower()
    assert "chatbot" in i.not_.lower() and "girlfriend" in i.not_.lower()
    assert "assistant" not in i.about.lower()


def test_the_self_description_is_stable():
    """A self-description that changes per call is one nobody can trust."""
    a, b = identity.identity(), identity.identity()
    assert a.describe() == b.describe()
    assert a.describe() != a.describe(short=True)


def test_her_face_is_the_real_one():
    i = identity.identity()
    f = i.face()
    assert set(f["assets"]) == set(face_mod.ASSETS)
    assert f["description"] == face_mod.describe()
    assert len(f["palette"]) >= 3
    for name in f["assets"].values():
        assert face_mod.asset_path_ok(name) if hasattr(face_mod, "asset_path_ok") else True


def test_the_person_beside_her_is_aryan():
    i = identity.identity()
    b = i.beside_me()
    assert b["name"] == "Aryan"
    assert b["description"] == people.person("aryan").description
    assert b["palette"] != i.face()["palette"], "his palette and hers must not be the same"


def test_the_capability_list_matches_the_registry_exactly():
    """The list is read from the module list; the registry is the truth. They must agree."""
    i = identity.identity()
    reg = default_registry()
    assert i.skills() == sorted(reg.skills), (i.skills(), sorted(reg.skills))
    assert "identity" in i.skills()


def test_identity_does_not_recurse_through_the_registry():
    """identity.skills() must not build the registry — its own skill is in it."""
    i = identity.identity()
    assert i.skills()                      # would hang or raise if it recursed
    assert i.capabilities()["skills"] == i.skills()


def test_the_origin_names_the_real_repo():
    o = identity.identity().origin
    assert o["repo"].endswith("ira-jarvis")
    assert "defaults.py" in o["default_model"]


def test_the_skill_answers_and_is_gated():
    assert SKILL.postcondition(SKILL.handler({"op": "who"}))
    assert SKILL.postcondition(SKILL.handler({"op": "capabilities"}))
    assert "Aryan" in SKILL.handler({"op": "origin"})
    rep = default_registry().report()
    assert not rep["failures"], rep["failures"]


def test_routing_prefers_identity_over_the_generic_skill():
    reg = default_registry()
    for q in ("what is your name", "who are you", "what can you do"):
        assert reg.route(q).name == "identity", q
    assert reg.route("who is Aryan").name == "people"
    assert reg.route("what do you look like").name == "face"


def test_every_module_file_is_listed():
    i = identity.identity()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    on_disk = sorted(f[:-3] for f in os.listdir(os.path.join(here, "ira_ai"))
                     if f.endswith(".py") and not f.startswith("__"))
    assert i.modules() == on_disk


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(_run_all())
